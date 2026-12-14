//go:build heldout

package jpegn_test

import (
	"bytes"
	"image"
	"sync"
	"testing"

	"github.com/gen2brain/jpegn"
)

// The held-out split must stay outside every change: synthetic 24 MP streams
// generated once per run across the samplings and codings the decoder
// supports, plus committed streams the train benchmarks do not touch.
// Compare with -tags heldout before and after an optimization; a gain that
// does not reproduce here is overfitting.

const heldoutW, heldoutH = 6000, 4000

var (
	heldoutOnce sync.Once
	heldoutSrc  *image.NRGBA
	heldoutGray *image.Gray
)

// heldoutSource builds a deterministic 24 MP source with photo-like
// statistics: smooth gradients plus bounded noise, so Huffman runs, AC
// magnitudes and chroma edges resemble a camera frame rather than flat noise.
func heldoutSource() (*image.NRGBA, *image.Gray) {
	heldoutOnce.Do(func() {
		src := image.NewNRGBA(image.Rect(0, 0, heldoutW, heldoutH))
		gray := image.NewGray(image.Rect(0, 0, heldoutW, heldoutH))

		var rnd uint32 = 0x2545F491

		next := func() uint32 {
			rnd ^= rnd << 13
			rnd ^= rnd >> 17
			rnd ^= rnd << 5

			return rnd
		}

		for y := range heldoutH {
			grow := gray.Pix[y*gray.Stride : (y+1)*gray.Stride]
			row := src.Pix[y*src.Stride : (y+1)*src.Stride]

			for x := range heldoutW {
				// Smooth ramps in each direction crossed with fine detail.
				base := (x * 255 / heldoutW) + (y * 255 / heldoutH)
				yy := uint8(clamp8(base + int(next()%33) - 16))

				grow[x] = yy
				row[x*4+0] = uint8(clamp8(int(yy) + int(next()%41) - 20))
				row[x*4+1] = yy
				row[x*4+2] = uint8(clamp8(255 - int(yy) + int(next()%41) - 20))
				row[x*4+3] = 255
			}
		}

		heldoutSrc, heldoutGray = src, gray
	})

	return heldoutSrc, heldoutGray
}

func clamp8(v int) int {
	if v < 0 {
		return 0
	}

	if v > 255 {
		return 255
	}

	return v
}

// heldoutEncode encodes src with opts once.
func heldoutEncode(b *testing.B, m image.Image, opts *jpegn.EncodeOptions) []byte {
	b.Helper()

	var buf bytes.Buffer
	if err := jpegn.Encode(&buf, m, opts); err != nil {
		b.Fatal(err)
	}

	return buf.Bytes()
}

// BenchmarkHeldout24MP420 decodes a synthetic 24 MP 4:2:0 baseline stream.
func BenchmarkHeldout24MP420(b *testing.B) {
	src, _ := heldoutSource()
	data := heldoutEncode(b, src, &jpegn.EncodeOptions{Quality: 90, Subsampling: jpegn.Subsample420})
	benchmarkHotpathCase(b, data, &jpegn.Options{AutoRotate: true})
}

// BenchmarkHeldout24MP422 decodes a synthetic 24 MP 4:2:2 baseline stream.
func BenchmarkHeldout24MP422(b *testing.B) {
	src, _ := heldoutSource()
	data := heldoutEncode(b, src, &jpegn.EncodeOptions{Quality: 90, Subsampling: jpegn.Subsample422})
	benchmarkHotpathCase(b, data, &jpegn.Options{AutoRotate: true})
}

// BenchmarkHeldout24MP444 decodes a synthetic 24 MP 4:4:4 baseline stream.
func BenchmarkHeldout24MP444(b *testing.B) {
	src, _ := heldoutSource()
	data := heldoutEncode(b, src, &jpegn.EncodeOptions{Quality: 90, Subsampling: jpegn.Subsample444})
	benchmarkHotpathCase(b, data, &jpegn.Options{AutoRotate: true})
}

// BenchmarkHeldout24MPGray decodes a synthetic 24 MP grayscale stream.
func BenchmarkHeldout24MPGray(b *testing.B) {
	_, gray := heldoutSource()
	data := heldoutEncode(b, gray, &jpegn.EncodeOptions{Quality: 90, Subsampling: jpegn.SubsampleGray})
	benchmarkHotpathCase(b, data, nil)
}

// BenchmarkHeldout24MPProgressive decodes a synthetic 24 MP progressive 4:2:0 stream.
func BenchmarkHeldout24MPProgressive(b *testing.B) {
	src, _ := heldoutSource()
	data := heldoutEncode(b, src, &jpegn.EncodeOptions{Quality: 90, Subsampling: jpegn.Subsample420, Progressive: true})
	benchmarkHotpathCase(b, data, nil)
}

// BenchmarkHeldout24MP420RGBA decodes a synthetic 24 MP stream to RGBA.
func BenchmarkHeldout24MP420RGBA(b *testing.B) {
	src, _ := heldoutSource()
	data := heldoutEncode(b, src, &jpegn.EncodeOptions{Quality: 90, Subsampling: jpegn.Subsample420})
	benchmarkHotpathCase(b, data, &jpegn.Options{ToRGBA: true, UpsampleMethod: jpegn.CatmullRom})
}

// BenchmarkHeldout411 decodes a committed 4:1:1 stream the train split omits.
func BenchmarkHeldout411(b *testing.B) {
	benchmarkHotpathCase(b, readHotpathTestdata(b, "test.411.jpg"), nil)
}

// BenchmarkHeldout420Odd decodes a committed odd-sized 4:2:0 stream.
func BenchmarkHeldout420Odd(b *testing.B) {
	benchmarkHotpathCase(b, readHotpathTestdata(b, "test.420.odd.jpg"), nil)
}

// BenchmarkHeldoutProgressiveOdd decodes a committed odd-sized progressive stream.
func BenchmarkHeldoutProgressiveOdd(b *testing.B) {
	benchmarkHotpathCase(b, readHotpathTestdata(b, "test.420.progressive.odd.jpg"), nil)
}
