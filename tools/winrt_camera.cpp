// winrt_camera.cpp - tiny WinRT MediaCapture frame helper for hands_control.
// Used as a capture fallback on Windows machines where OpenCV's DirectShow /
// MSMF VideoCapture cannot open the integrated camera.
//
// Protocol on stdout: 8-byte little-endian header (uint32 width, uint32 height)
// followed by raw BGRA8 frames (width*height*4 bytes each). Diagnostics go to
// stderr. Build with MSVC + Windows SDK (C++/WinRT headers), link windowsapp.lib.

#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.Graphics.h>
#include <winrt/Windows.Graphics.Imaging.h>
#include <winrt/Windows.Media.h>
#include <winrt/Windows.Media.Capture.h>
#include <winrt/Windows.Media.Capture.Frames.h>
#include <windows.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#pragma comment(lib, "windowsapp.lib")
#pragma comment(lib, "user32.lib")

using namespace winrt;
using namespace Windows::Media;
using namespace Windows::Media::Capture;
using namespace Windows::Media::Capture::Frames;
using namespace Windows::Graphics::Imaging;

struct __declspec(uuid("5b0d3235-4dba-4d44-865e-8f1d0e4fd04d")) IMemoryBufferByteAccess : IUnknown {
    virtual HRESULT __stdcall GetBuffer(uint8_t** buffer, uint32_t* capacity) = 0;
};

// The helper runs in a single-threaded apartment (MediaCapture on some systems
// only enumerates capture devices there). Pump Win32 messages while waiting so
// WinRT async completions can be delivered.
template <typename T>
static T wait_for(Windows::Foundation::IAsyncOperation<T> const& op) {
    while (op.Status() == Windows::Foundation::AsyncStatus::Started) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        Sleep(1);
    }
    if (op.Status() == Windows::Foundation::AsyncStatus::Canceled) throw hresult_canceled();
    if (op.Status() == Windows::Foundation::AsyncStatus::Error) throw hresult_error(op.ErrorCode());
    return op.GetResults();
}

static void wait_for(Windows::Foundation::IAsyncAction const& op) {
    while (op.Status() == Windows::Foundation::AsyncStatus::Started) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        Sleep(1);
    }
    if (op.Status() == Windows::Foundation::AsyncStatus::Canceled) throw hresult_canceled();
    if (op.Status() == Windows::Foundation::AsyncStatus::Error) throw hresult_error(op.ErrorCode());
    op.GetResults();
}

static bool write_all(HANDLE h, const void* data, DWORD size) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (size > 0) {
        DWORD chunk = size;
        DWORD written = 0;
        if (!WriteFile(h, p, chunk, &written, nullptr) || written == 0) return false;
        p += written;
        size -= written;
    }
    return true;
}

int wmain(int argc, wchar_t** argv) {
    int reqW = 640, reqH = 480;
    if (argc >= 3) {
        reqW = _wtoi(argv[1]);
        reqH = _wtoi(argv[2]);
    }
    if (reqW <= 0) reqW = 640;
    if (reqH <= 0) reqH = 480;

    init_apartment(apartment_type::single_threaded);
    const wchar_t* stage = L"init_media_capture";
    try {
        MediaCapture cap;
        MediaCaptureInitializationSettings settings;
        settings.StreamingCaptureMode(StreamingCaptureMode::Video);
        settings.MemoryPreference(MediaCaptureMemoryPreference::Cpu);
        wait_for(cap.InitializeAsync(settings));
        stage = L"frame_sources";

        MediaFrameSource source{nullptr};
        for (auto const& kv : cap.FrameSources()) {
            if (kv.Value().Info().SourceKind() == MediaFrameSourceKind::Color) {
                source = kv.Value();
                break;
            }
        }
        if (!source) {
            fwprintf(stderr, L"winrt_camera: no color frame source\n");
            return 2;
        }

        stage = L"create_frame_reader";
        MediaFrameReader reader{nullptr};
        try {
            BitmapSize size;
            size.Width = static_cast<uint32_t>(reqW);
            size.Height = static_cast<uint32_t>(reqH);
            reader = wait_for(cap.CreateFrameReaderAsync(source, L"Bgra8", size));
        } catch (hresult_error const& e) {
            fwprintf(stderr, L"winrt_camera: requested %dx%d unavailable (%08X), using source default\n", reqW, reqH, static_cast<unsigned>(e.code()));
            reader = wait_for(cap.CreateFrameReaderAsync(source, L"Bgra8"));
        }
        stage = L"start_reader";
        auto status = wait_for(reader.StartAsync());
        if (status != MediaFrameReaderStartStatus::Success) {
            fwprintf(stderr, L"winrt_camera: start failed, status=%d\n", static_cast<int>(status));
            return 3;
        }

        HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
        int outW = 0, outH = 0;
        std::vector<uint8_t> rowBuf;

        for (;;) {
            MediaFrameReference frame = reader.TryAcquireLatestFrame();
            if (!frame) {
                Sleep(2);
                continue;
            }
            auto vmf = frame.VideoMediaFrame();
            if (!vmf) continue;
            auto fmt = vmf.VideoFormat();
            int w = static_cast<int>(fmt.Width());
            int h = static_cast<int>(fmt.Height());
            if (w <= 0 || h <= 0) continue;

            SoftwareBitmap bitmap = vmf.SoftwareBitmap();
            VideoFrame vf{nullptr};
            if (!bitmap) {
                vf = vmf.GetVideoFrame();
                if (vf) {
                    if (vf.SoftwareBitmap()) {
                        bitmap = vf.SoftwareBitmap();
                    } else if (vf.Direct3DSurface()) {
                        // GPU-backed frame: copy the surface into a CPU bitmap.
                        bitmap = wait_for(SoftwareBitmap::CreateCopyFromSurfaceAsync(vf.Direct3DSurface()));
                    }
                }
            }
            if (!bitmap) {
                fwprintf(stderr, L"winrt_camera: frame has no software bitmap\n");
                continue;
            }
            stage = L"bitmap_lock";
            SoftwareBitmap converted{nullptr};
            if (bitmap.BitmapPixelFormat() != BitmapPixelFormat::Bgra8) {
                converted = SoftwareBitmap::Convert(bitmap, BitmapPixelFormat::Bgra8, BitmapAlphaMode::Premultiplied);
                bitmap = converted;
            }

            auto buffer = bitmap.LockBuffer(BitmapBufferAccessMode::Read);
            auto reference = buffer.CreateReference();
            auto access = reference.as<IMemoryBufferByteAccess>();
            uint8_t* ptr = nullptr;
            uint32_t capacity = 0;
            if (FAILED(access->GetBuffer(&ptr, &capacity))) {
                fwprintf(stderr, L"winrt_camera: GetBuffer failed\n");
                return 4;
            }
            auto plane = buffer.GetPlaneDescription(0);
            if (outW == 0) {
                outW = w; outH = h;
                rowBuf.resize(static_cast<size_t>(w) * 4);
                uint8_t header[8];
                header[0] = static_cast<uint8_t>(w & 0xFF);
                header[1] = static_cast<uint8_t>((w >> 8) & 0xFF);
                header[2] = static_cast<uint8_t>((w >> 16) & 0xFF);
                header[3] = static_cast<uint8_t>((w >> 24) & 0xFF);
                header[4] = static_cast<uint8_t>(h & 0xFF);
                header[5] = static_cast<uint8_t>((h >> 8) & 0xFF);
                header[6] = static_cast<uint8_t>((h >> 16) & 0xFF);
                header[7] = static_cast<uint8_t>((h >> 24) & 0xFF);
                if (!write_all(out, header, 8)) return 0;
                fwprintf(stderr, L"winrt_camera: streaming %dx%d BGRA\n", w, h);
            }
            if (w == outW && h == outH) {
                for (int y = 0; y < h; ++y) {
                    memcpy(rowBuf.data(), ptr + plane.StartIndex + static_cast<size_t>(y) * plane.Stride, static_cast<size_t>(w) * 4);
                    if (!write_all(out, rowBuf.data(), static_cast<DWORD>(rowBuf.size()))) return 0;
                }
            }
            buffer.Close();
        }
    } catch (hresult_error const& e) {
        fwprintf(stderr, L"winrt_camera: error at %s: %08X: %s\n", stage, static_cast<unsigned>(e.code()), e.message().c_str());
        return 1;
    } catch (...) {
        fwprintf(stderr, L"winrt_camera: unknown error\n");
        return 1;
    }
}
