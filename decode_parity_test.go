package jpegn

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// decodeParityCase pins one decode's exact output: type, bounds, strides, and
// every stored sample. The hashes were taken from the decoder before the
// entropy and scan-loop rework that followed, so any drift in a block's
// coefficients, chroma planes, or output geometry shows up here. The
// progressive entries cover every sampling the decoder accepts, odd geometry,
// restart markers, and the scaled and RGBA output paths.
type decodeParityCase struct {
	file  string
	opts  *Options
	want  string // AAN IDCT: the scalar and SSE paths
	islow string // ISLOW IDCT: the AVX2 path; empty when the case runs no 8x8 IDCT
}

func parityPixelHash(img image.Image) string {
	h := sha256.New()

	switch m := img.(type) {
	case *image.YCbCr:
		b := m.Rect
		fmt.Fprintf(h, "ycbcr:%d,%d,%dx%d:y%d:c%d:", b.Min.X, b.Min.Y, b.Dx(), b.Dy(), m.YStride, m.CStride)
		_, _ = h.Write(m.Y)
		_, _ = h.Write(m.Cb)
		_, _ = h.Write(m.Cr)
	case *image.Gray:
		fmt.Fprintf(h, "gray:%d,%d,%dx%d:s%d:", m.Rect.Min.X, m.Rect.Min.Y, m.Rect.Dx(), m.Rect.Dy(), m.Stride)
		_, _ = h.Write(m.Pix)
	case *image.RGBA:
		fmt.Fprintf(h, "rgba:%d,%d,%dx%d:s%d:", m.Rect.Min.X, m.Rect.Min.Y, m.Rect.Dx(), m.Rect.Dy(), m.Stride)
		_, _ = h.Write(m.Pix)
	case *image.NRGBA:
		fmt.Fprintf(h, "nrgba:%d,%d,%dx%d:s%d:", m.Rect.Min.X, m.Rect.Min.Y, m.Rect.Dx(), m.Rect.Dy(), m.Stride)
		_, _ = h.Write(m.Pix)
	default:
		b := img.Bounds()
		fmt.Fprintf(h, "%T:%dx%d:", img, b.Dx(), b.Dy())
	}

	return hex.EncodeToString(h.Sum(nil))
}

func TestDecodeParityPinned(t *testing.T) {
	eachTier(t, testDecodeParityPinned)
}

func testDecodeParityPinned(t *testing.T) {
	cases := []decodeParityCase{
		{"test.420.jpg", nil, "460772828e59f0146214eed16722863f4415ef87f49311c8ab26ce863c42f7e9",
			"74e0157e15107abdb0d1b5765799acc45144fb63c3f483f6c941a9d8fc78dd05"},
		{"test.420.odd.jpg", nil, "051297d47c360a3f537332a4097cb7bf00e383f7d2d7c65b6152574bf8e881d8",
			"858ae78671fe9f8836de901ad62834b447c3d5aace15bc40d1117c99dbbc89e6"},
		{"test.420.noninterleaved.jpg", nil, "651157f699aec53e16a84833eeb58ec50cc2696feb9900522109f786a7845fac",
			"9a4fc8607d304e661c6d7a9ccd5427e690bc074def50a646a1bb4d1ab8c30561"},
		{"test.422.jpg", nil, "0589a80937e2a11b0c15979fc100590227dca74c9083f9e0a56e2fda123519c6",
			"f8786431b924b3494a903a59e8af5b527478f985a3d4f9bc5a2932bc73de3e61"},
		{"test.444.jpg", nil, "c5a085288488f91a13b24e182d361b06413fe8a6ddb87fa75ffcfb3dad22bbcd",
			"4cb71bc64a4477ae574e2f80c87302bcb7b1fa07a2d5b82284c6f0538555ccc9"},
		{"test.411.jpg", nil, "99d0eff049da5300c8c0922ff4162a5df5949261e257b26129eebe9559bc6e2b",
			"b923da5c824a6e6dcb959e4c6ecc3d1b002869d7df9a715664f4598585f4a700"},
		{"test.gray.jpg", nil, "3ab9ee21adb648649523814b2a1a4596e546cdb0571f9cd37b520aca8cd057d6",
			"51381fba543c9a6fdca072238b487d89321ab4615875b8dc9e0d7fa15e643479"},
		{"test.420.progressive.jpg", nil, "460772828e59f0146214eed16722863f4415ef87f49311c8ab26ce863c42f7e9",
			"74e0157e15107abdb0d1b5765799acc45144fb63c3f483f6c941a9d8fc78dd05"},
		{"test.420.progressive.rst.jpg", nil, "9088c845aecc06db35c957c5c658095ec13cb45e2f3d6e59b6fe445ea80ef9cb",
			"e680d6a776a059c1ace46b6594c0a56efeefd646d27993fa0837a4cc4a7e4d35"},
		{"test.420.orientation.jpg", &Options{AutoRotate: true}, "4c05bc64802faa8883b03a47fa582d2fcbe31951820e468242b9653d96202000",
			"42bc9b4f2c8881a0ad57e0e8c00041a6e044a9614aa534d228beaa80fc7006c8"},
		{"test.420.jpg", &Options{ScaleDenom: 2}, "652e8e8edb805a716e82866dba36462ab693a338cbcaabd094201a727325458b", ""},
		{"test.420.jpg", &Options{ScaleDenom: 4}, "6317fe9fbe2cef4ec60a6b7c3eaabcef53d718e7bf103555a6cf02c5c9bd9558", ""},
		{"test.420.jpg", &Options{ScaleDenom: 8}, "bdc1ebe95fda5de255967bec0b44142e46c9793d47ddf079ae63de0519d39c52", ""},
		{"test.420.jpg", &Options{ToRGBA: true}, "b609a528713dd5ccc3e54f69bc1ebe0369259322c26e25205fdb79a93776d0ab",
			"000d00aa1e6d6fd541724a3ce9c48e6518f36229d3f0b4a78c0e69f49c450be3"},
		{"test.410.progressive.jpg", nil, "a2403669d4e05d2ad81f456841d1cece47af245e251a4b36847710ef09cffc53",
			"a1295bdc15463ce3c8d1f09df8eca6b688605b0e70a896b437f9acbfdc19920e"},
		{"test.411.progressive.jpg", nil, "99d0eff049da5300c8c0922ff4162a5df5949261e257b26129eebe9559bc6e2b",
			"b923da5c824a6e6dcb959e4c6ecc3d1b002869d7df9a715664f4598585f4a700"},
		{"test.422.progressive.jpg", nil, "0589a80937e2a11b0c15979fc100590227dca74c9083f9e0a56e2fda123519c6",
			"f8786431b924b3494a903a59e8af5b527478f985a3d4f9bc5a2932bc73de3e61"},
		{"test.440.progressive.jpg", nil, "7bcd5efdb56c9048975d759cdf56f0308658326cc98a272926f8ccdaddddaa8c",
			"7701ff34576ee3ddad9f88a1b37e395f1afad8d3d89b06c9b7506839bf48bbde"},
		{"test.444.progressive.jpg", nil, "c5a085288488f91a13b24e182d361b06413fe8a6ddb87fa75ffcfb3dad22bbcd",
			"4cb71bc64a4477ae574e2f80c87302bcb7b1fa07a2d5b82284c6f0538555ccc9"},
		{"test.gray.progressive.jpg", nil, "3ab9ee21adb648649523814b2a1a4596e546cdb0571f9cd37b520aca8cd057d6",
			"51381fba543c9a6fdca072238b487d89321ab4615875b8dc9e0d7fa15e643479"},
		{"test.rgb.progressive.jpg", nil, "c540ce10a2b06c7e35969019d0d90189c5b6b30b98d5cd2539b62f57b197c10b",
			"8a3a44e7492a8a65aa1d7207cf6a25a0a0a28e824a5d7c7a053c667cdc03adb3"},
		{"test.420.progressive.odd.jpg", nil, "e00c9145033098427eb6689553cb2448f5e9ca6cf75fa8ac5ea090efe675928c",
			"bc312447d5aa8c00b24c586d92b9fd24d4fcff5425d8f774c3d2d07ed3dd032b"},
		{"test.420.progressive.jpg", &Options{ScaleDenom: 2}, "652e8e8edb805a716e82866dba36462ab693a338cbcaabd094201a727325458b", ""},
		{"test.420.progressive.jpg", &Options{ScaleDenom: 4}, "6317fe9fbe2cef4ec60a6b7c3eaabcef53d718e7bf103555a6cf02c5c9bd9558", ""},
		{"test.420.progressive.jpg", &Options{ScaleDenom: 8}, "bdc1ebe95fda5de255967bec0b44142e46c9793d47ddf079ae63de0519d39c52", ""},
		{"test.420.progressive.jpg", &Options{ToRGBA: true}, "b609a528713dd5ccc3e54f69bc1ebe0369259322c26e25205fdb79a93776d0ab",
			"000d00aa1e6d6fd541724a3ce9c48e6518f36229d3f0b4a78c0e69f49c450be3"},
		{"test.420.progressive.odd.jpg", &Options{ScaleDenom: 2}, "9b6e6f5bb06478a88d411ea0e30c5a393a35083ca3c3d2ec3ab74c93ed6f112c", ""},
	}

	for _, tc := range cases {
		data, err := os.ReadFile(filepath.Join("testdata", tc.file))
		if err != nil {
			t.Fatalf("%s: %v", tc.file, err)
		}

		img, err := Decode(bytes.NewReader(data), tc.opts)
		if err != nil {
			t.Fatalf("%s: %v", tc.file, err)
		}

		want := tc.want
		if islowIDCT() && tc.islow != "" {
			want = tc.islow
		}

		if got := parityPixelHash(img); got != want {
			t.Errorf("%s (opts %+v): decoded pixels hash to %s, want %s", tc.file, tc.opts, got, want)
		}
	}
}

// orientationTagged splices an EXIF orientation segment in after SOI.
func orientationTagged(data []byte, orientation uint16) []byte {
	payload := []byte{'E', 'x', 'i', 'f', 0, 0,
		'I', 'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00,
		0x01, 0x00, // one IFD entry
		0x12, 0x01, // Orientation
		0x03, 0x00, // SHORT
		0x01, 0x00, 0x00, 0x00, // count 1
		0, 0, 0, 0, // value, filled below
		0x00, 0x00, 0x00, 0x00, // no next IFD
	}
	payload[24] = byte(orientation)
	payload[25] = byte(orientation >> 8)

	segLen := len(payload) + 2
	seg := []byte{0xFF, 0xE1, byte(segLen >> 8), byte(segLen)}

	out := make([]byte, 0, len(data)+len(seg)+len(payload))
	out = append(out, data[:2]...)
	out = append(out, seg...)
	out = append(out, payload...)

	return append(out, data[2:]...)
}

// TestDecodeParityCMYKAutoRotate pins the four-component AutoRotate path: a
// CMYK frame is the one case that stays RGBA after rotation and the only one
// whose final buffer is allocated after the EXIF segment is read.
func TestDecodeParityCMYKAutoRotate(t *testing.T) {
	eachTier(t, testDecodeParityCMYKAutoRotate)
}

func testDecodeParityCMYKAutoRotate(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "test.cmyk.jpg"))
	if err != nil {
		t.Fatal(err)
	}

	img, err := Decode(bytes.NewReader(orientationTagged(data, 6)), &Options{AutoRotate: true})
	if err != nil {
		t.Fatalf("decoding the rotated CMYK frame: %v", err)
	}

	ref, err := Decode(bytes.NewReader(data), nil)
	if err != nil {
		t.Fatal(err)
	}

	b, rb := img.Bounds(), ref.Bounds()
	if b.Dx() != rb.Dy() || b.Dy() != rb.Dx() {
		t.Fatalf("rotated bounds are %dx%d, want the transposed %dx%d", b.Dx(), b.Dy(), rb.Dy(), rb.Dx())
	}

	want := "ab590cbb23cff03ae764248df8155c4cca16f888d2c9673e4f2da8d54c29a602"
	if islowIDCT() {
		want = "a7a1f4a824528fdeffc4344e2699ea9c56fd834d57a7e5954c42c7f7a6318e7a"
	}

	if got := parityPixelHash(img); got != want {
		t.Errorf("rotated CMYK pixels hash to %s, want %s", got, want)
	}
}

// TestFastACMatchesVLC pins the fused AC table against the general VLC path:
// every entry the fast table can resolve must consume the same number of bits
// and yield the same value (or the same EOB/ZRL symbol) as getVLC. The slow
// path is fed the same nine look-ahead bits padded with ones, so a code is
// never cut short by missing data.
func TestFastACMatchesVLC(t *testing.T) {
	for _, tbl := range []*huffTable{&defaultACLumaHuff, &defaultACChromaHuff} {
		for i := range tbl.fastAC {
			e := tbl.fastAC[i]
			if e == 0 {
				continue
			}

			d := newDecoder()
			d.buf = uint64(i)<<(64-fastACBits) | (1<<(64-fastACBits) - 1)
			d.bufBits = 64

			var code uint8
			value := d.getVLC(tbl, &code)

			if used, want := 64-d.bufBits, int(e&15); used != want {
				t.Fatalf("entry %#x consumed %d bits, fused table says %d", i, used, want)
			}

			if e>>8 == 0 {
				if run := int(e>>4) & 15; run != 0 && run != 15 {
					t.Fatalf("entry %#x encodes an invalid zero-value run %d", i, run)
				}

				if code != 0x00 && code != 0xF0 {
					t.Fatalf("entry %#x resolved to symbol %#x, want EOB or ZRL", i, code)
				}

				if e>>4&15 == 15 && code != 0xF0 {
					t.Fatalf("entry %#x resolves to %#x, want ZRL", i, code)
				}

				continue
			}

			if value != int(e>>8) {
				t.Fatalf("entry %#x decodes to %d, fused table says %d", i, value, int(e>>8))
			}

			if code&15 == 0 {
				t.Fatalf("entry %#x carries a value but symbol %#x has no magnitude bits", i, code)
			}
		}
	}
}

// TestDCOnlyFillMatchesIDCT checks the constant tile the DC-only fast path
// writes against the IDCT for every coefficient a dequantized DC can hold.
func TestDCOnlyFillMatchesIDCT(t *testing.T) {
	const stride = 16

	for dc := int32(-dequantLimit); dc <= dequantLimit; dc++ {
		blk := [64]int32{0: dc}
		want := make([]byte, stride*8)
		idct(&blk, want, 0, stride)

		v := uint64(clamp(((dc<<3)+32)>>6 + 128))
		v |= v << 8
		v |= v << 16
		v |= v << 32

		got := make([]byte, stride*8)
		for y := range 8 {
			binary.LittleEndian.PutUint64(got[y*stride:], v)
		}

		for y := range 8 {
			for x := range 8 {
				if got[y*stride+x] != want[y*stride+x] {
					t.Fatalf("dc %d: fast fill wrote %d at (%d,%d), IDCT writes %d",
						dc, got[y*stride+x], x, y, want[y*stride+x])
				}
			}
		}
	}
}

// TestDecodeTruncatedRSTParity decodes test.420.progressive.rst.jpg cut one
// byte before, at, and one byte after the 0xFF of every restart marker, at
// every output scale. Progressive AC refinement refills the bit buffer ahead
// of the symbols it reads; a refill that swallows the lone 0xFF of a truncated
// restart marker leaves no bytes behind for the restart handler, so the scan
// after it decodes differently. The digests pin the pixels of every cut and
// scale to what the demand-only decoder produced, so a refill that reaches
// past the data shows up as a changed stream instead of a silently different
// image.
func TestDecodeTruncatedRSTParity(t *testing.T) {
	eachTier(t, testDecodeTruncatedRSTParity)
}

func testDecodeTruncatedRSTParity(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "test.420.progressive.rst.jpg"))
	if err != nil {
		t.Fatal(err)
	}

	want := "67258d6ed61e916695211c4744d8c649a5c919abdf20c4f18401a6ec45b77a45"
	if islowIDCT() {
		want = "84f5b4c7ac5c19db10ecbe17fc90a2979c800e18885f12ef871ebb1f5296db79"
	}

	digest := sha256.New()

	for i := 0; i+1 < len(data); i++ {
		if data[i] != 0xFF || data[i+1]&0xF8 != 0xD0 {
			continue
		}

		for cut := i - 1; cut <= i+1; cut++ {
			for _, sc := range []int{1, 2, 4, 8} {
				fmt.Fprintf(digest, "%d/%d:", cut, sc)

				img, err := Decode(bytes.NewReader(data[:cut]), &Options{ScaleDenom: sc})
				if err != nil {
					fmt.Fprintf(digest, "error %v", err)

					continue
				}

				digest.Write([]byte(parityPixelHash(img)))
			}
		}
	}

	if got := hex.EncodeToString(digest.Sum(nil)); got != want {
		t.Errorf("truncated restart markers decode to %s, want %s", got, want)
	}
}

// TestDecodeTruncatedTail decodes a stream cut one byte at a time from its
// end: the entropy loop decides whether to refill on the bytes that remain,
// so the final marker and the empty tail must never panic.
func TestDecodeTruncatedTail(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "test.420.jpg"))
	if err != nil {
		t.Fatal(err)
	}

	for cut := 1; cut <= 16; cut++ {
		tail := data[:len(data)-cut]

		img, err := Decode(bytes.NewReader(tail), nil)
		if err != nil {
			continue
		}

		cfg, err := DecodeConfig(bytes.NewReader(tail))
		if err != nil {
			t.Fatalf("cut %d bytes off the tail: decode succeeded but config failed: %v", cut, err)
		}

		if b := img.Bounds(); b.Dx() != cfg.Width || b.Dy() != cfg.Height {
			t.Fatalf("cut %d bytes off the tail: decoded %dx%d, config says %dx%d", cut, b.Dx(), b.Dy(), cfg.Width, cfg.Height)
		}
	}
}

// TestFastDCMatchesVLC pins the fused DC table against the general VLC path:
// every entry it can resolve must consume the same number of bits and yield
// the same signed difference as getVLC reading the same eight look-ahead bits.
func TestFastDCMatchesVLC(t *testing.T) {
	for _, tbl := range []*huffTable{&defaultDCLumaHuff, &defaultDCChromaHuff} {
		for i := range tbl.fastDC {
			e := tbl.fastDC[i]
			if e == 0 {
				continue
			}

			d := newDecoder()
			d.buf = uint64(i)<<(64-fastDCBits) | (1<<(64-fastDCBits) - 1)
			d.bufBits = 64

			value := d.getVLC(tbl, nil)

			if used, want := 64-d.bufBits, int(e&15); used != want {
				t.Fatalf("entry %#x consumed %d bits, fused table says %d", i, used, want)
			}

			if want := int(e>>4) - 128; value != want {
				t.Fatalf("entry %#x decodes to %d, fused table says %d", i, value, want)
			}
		}
	}
}

// TestDecodeISLOWWithinAAN decodes every committed stream with each
// instruction set and checks the stored samples against the scalar decode:
// the ISLOW transform may move a sample by one level, never more, and the
// geometry and every other stage must match exactly. Corrupted streams can hold
// coefficient blocks no 8-bit encoder produces, where the transforms may
// differ further, so only their errors and geometry are compared.
func TestDecodeISLOWWithinAAN(t *testing.T) {
	files, err := filepath.Glob(filepath.Join("testdata", "*.jpg"))
	if err != nil {
		t.Fatal(err)
	}

	tiers := simdTiers()
	defer setTier(tiers[len(tiers)-1])

	for _, file := range files {
		data, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}

		setTier(tiers[0])

		ref, refErr := Decode(bytes.NewReader(data), nil)

		for _, tier := range tiers[1:] {
			setTier(tier)

			img, err := Decode(bytes.NewReader(data), nil)
			if (err == nil) != (refErr == nil) {
				t.Fatalf("%s [%s]: error %v, scalar error %v", file, tier, err, refErr)
			}

			if err != nil {
				continue
			}

			got, want := parityPlanes(img), parityPlanes(ref)
			if len(got) != len(want) || img.Bounds() != ref.Bounds() {
				t.Fatalf("%s [%s]: decoded %T %v, scalar %T %v", file, tier, img, img.Bounds(), ref, ref.Bounds())
			}

			if strings.Contains(file, "corrupted") {
				continue
			}

			for p := range got {
				if len(got[p]) != len(want[p]) {
					t.Fatalf("%s [%s]: plane %d holds %d samples, scalar %d", file, tier, p, len(got[p]), len(want[p]))
				}

				for i := range got[p] {
					d := int(got[p][i]) - int(want[p][i])
					if max(d, -d) > idctTolerance() {
						t.Fatalf("%s [%s]: plane %d sample %d is %d, scalar %d", file, tier, p, i, got[p][i], want[p][i])
					}
				}
			}
		}
	}
}

// parityPlanes returns the sample planes of a native decode.
func parityPlanes(img image.Image) [][]byte {
	switch m := img.(type) {
	case *image.YCbCr:
		return [][]byte{m.Y, m.Cb, m.Cr}
	case *image.Gray:
		return [][]byte{m.Pix}
	case *image.RGBA:
		return [][]byte{m.Pix}
	case *image.NRGBA:
		return [][]byte{m.Pix}
	}

	return nil
}
