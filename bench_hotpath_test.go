//go:build !heldout

package jpegn_test

import (
	"testing"

	"github.com/gen2brain/jpegn"
)

// The hotpath benchmarks measure Decode on a train split: the streams in
// testdata plus one real 24 MP camera JPEG named by JPEGN_TRAIN_JPEG, which is
// skipped when unset or absent. Each case decodes both serially (1t) and with
// every core (nt) so an optimization that helps entropy decoding but hurts
// memory bandwidth, or the reverse, shows up on both.

// BenchmarkHotpathTrain24MP measures Decode with AutoRotate on a 24 MP camera
// JPEG while keeping the native color space.
func BenchmarkHotpathTrain24MP(b *testing.B) {
	data := hotpathTrainJPEG(b)
	benchmarkHotpathCase(b, data, &jpegn.Options{AutoRotate: true})
}

// BenchmarkHotpathTrain24MPRGBA is the same stream decoded to RGBA with
// Catmull-Rom chroma upsampling, the render path for a resized original.
func BenchmarkHotpathTrain24MPRGBA(b *testing.B) {
	data := hotpathTrainJPEG(b)
	benchmarkHotpathCase(b, data, &jpegn.Options{ToRGBA: true, UpsampleMethod: jpegn.CatmullRom})
}

// BenchmarkHotpathTrain420 decodes a small committed 4:2:0 baseline stream.
func BenchmarkHotpathTrain420(b *testing.B) {
	benchmarkHotpathCase(b, readHotpathTestdata(b, "test.420.jpg"), nil)
}

// BenchmarkHotpathTrain422 decodes a small committed 4:2:2 baseline stream.
func BenchmarkHotpathTrain422(b *testing.B) {
	benchmarkHotpathCase(b, readHotpathTestdata(b, "test.422.jpg"), nil)
}

// BenchmarkHotpathTrain444 decodes a small committed 4:4:4 baseline stream.
func BenchmarkHotpathTrain444(b *testing.B) {
	benchmarkHotpathCase(b, readHotpathTestdata(b, "test.444.jpg"), nil)
}

// BenchmarkHotpathTrainGray decodes a small committed grayscale stream.
func BenchmarkHotpathTrainGray(b *testing.B) {
	benchmarkHotpathCase(b, readHotpathTestdata(b, "test.gray.jpg"), nil)
}

// BenchmarkHotpathTrainProgressive420 decodes a progressive 4:2:0 stream.
func BenchmarkHotpathTrainProgressive420(b *testing.B) {
	benchmarkHotpathCase(b, readHotpathTestdata(b, "test.420.progressive.jpg"), nil)
}

// BenchmarkHotpathTrainRst420 decodes a progressive 4:2:0 stream with restart markers.
func BenchmarkHotpathTrainRst420(b *testing.B) {
	benchmarkHotpathCase(b, readHotpathTestdata(b, "test.420.progressive.rst.jpg"), nil)
}
