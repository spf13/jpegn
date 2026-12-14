package jpegn_test

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/gen2brain/jpegn"
)

// benchmarkHotpathCase decodes data once per iteration with opts, serially
// (1t) and with every core (nt).
func benchmarkHotpathCase(b *testing.B, data []byte, opts *jpegn.Options) {
	b.Helper()

	b.Run("1t", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(data)))

		for b.Loop() {
			img, err := jpegn.Decode(bytes.NewReader(data), opts)
			if err != nil {
				b.Fatal(err)
			}

			_ = img
		}
	})

	b.Run("nt", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(data)))

		b.RunParallel(func(pb *testing.PB) {
			for pb.Next() {
				img, err := jpegn.Decode(bytes.NewReader(data), opts)
				if err != nil {
					b.Error(err)

					return
				}

				_ = img
			}
		})
	})
}

// readHotpathTestdata loads a stream committed under testdata.
func readHotpathTestdata(b *testing.B, name string) []byte {
	b.Helper()

	data, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		b.Fatal(err)
	}

	return data
}

// hotpathTrainJPEG returns the real camera JPEG JPEGN_TRAIN_JPEG names.
func hotpathTrainJPEG(b *testing.B) []byte {
	b.Helper()

	path := os.Getenv("JPEGN_TRAIN_JPEG")
	if path == "" {
		b.Skip("set JPEGN_TRAIN_JPEG to the 24 MP train JPEG")
	}

	data, err := os.ReadFile(path)
	if err != nil {
		b.Skipf("train JPEG unavailable: %v", err)
	}

	return data
}
