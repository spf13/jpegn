//go:build amd64 && !noasm

package jpegn

import (
	"math/rand"
	"testing"
)

// islowReference is a scalar transcription of the IJG accurate integer IDCT
// (jidctint.c, 13-bit constants, two extra bits between the passes), the
// transform idctAVX2 implements with 16-bit multiplies.
func islowReference(in *[64]int32) [64]byte {
	const (
		constBits = 13
		pass1Bits = 2

		fix0298631336 = 2446
		fix0390180644 = 3196
		fix0541196100 = 4433
		fix0765366865 = 6270
		fix0899976223 = 7373
		fix1175875602 = 9633
		fix1501321110 = 12299
		fix1847759065 = 15137
		fix1961570560 = 16069
		fix2053119869 = 16819
		fix2562915447 = 20995
		fix3072711026 = 25172
	)

	idct1D := func(v [8]int64) [8]int64 {
		z1 := (v[2] + v[6]) * fix0541196100
		tmp2 := z1 - v[6]*fix1847759065
		tmp3 := z1 + v[2]*fix0765366865
		tmp0 := (v[0] + v[4]) << constBits
		tmp1 := (v[0] - v[4]) << constBits

		tmp10, tmp13 := tmp0+tmp3, tmp0-tmp3
		tmp11, tmp12 := tmp1+tmp2, tmp1-tmp2

		t0, t1, t2, t3 := v[7], v[5], v[3], v[1]
		z1 = t0 + t3
		z2 := t1 + t2
		z3 := t0 + t2
		z4 := t1 + t3
		z5 := (z3 + z4) * fix1175875602

		t0 *= fix0298631336
		t1 *= fix2053119869
		t2 *= fix3072711026
		t3 *= fix1501321110
		z1 *= -fix0899976223
		z2 *= -fix2562915447
		z3 = z3*-fix1961570560 + z5
		z4 = z4*-fix0390180644 + z5

		t0 += z1 + z3
		t1 += z2 + z4
		t2 += z2 + z3
		t3 += z1 + z4

		return [8]int64{
			tmp10 + t3, tmp11 + t2, tmp12 + t1, tmp13 + t0,
			tmp13 - t0, tmp12 - t1, tmp11 - t2, tmp10 - t3,
		}
	}

	var ws [64]int64

	for x := range 8 {
		var col [8]int64
		for y := range 8 {
			col[y] = int64(in[y*8+x])
		}

		res := idct1D(col)
		for y := range 8 {
			ws[y*8+x] = (res[y] + 1<<(constBits-pass1Bits-1)) >> (constBits - pass1Bits)
		}
	}

	var out [64]byte

	for y := range 8 {
		var row [8]int64
		copy(row[:], ws[y*8:y*8+8])

		res := idct1D(row)
		for x := range 8 {
			const shift = constBits + pass1Bits + 3
			v := (res[x]+1<<(shift-1))>>shift + 128
			out[y*8+x] = byte(min(max(v, 0), 255))
		}
	}

	return out
}

// TestIdctAVX2MatchesISLOW checks the 16-bit AVX2 transform bit for bit
// against the scalar ISLOW reference on every block it accepts, and checks
// that it accepts every block a valid 8-bit stream can produce.
func TestIdctAVX2MatchesISLOW(t *testing.T) {
	if !hasAVX2 {
		t.Skip("no AVX2")
	}

	rng := rand.New(rand.NewSource(1180))

	for _, stride := range []int{8, 24} {
		for _, lim := range []int32{1, 16, 255, 1023, 2047, dequantLimit} {
			declined := 0

			for n := range 20000 {
				var blk [64]int32

				// Sparse blocks with a decaying spectrum look like real data;
				// dense ones at the limit stress the 16-bit range.
				dense := n%4 == 0
				for i := range blk {
					l := lim
					if !dense {
						if rng.Intn(4) != 0 {
							continue
						}

						l = max(1, lim>>(i/8+i%8))
					}

					blk[i] = rng.Int31n(2*l+1) - l
				}

				want := islowReference(&blk)
				got := make([]byte, 7*stride+8)

				in := blk
				if !idctAVX2(&in, got, 0, stride) {
					declined++

					if !dense && lim <= 1023 {
						t.Fatalf("limit %d case %d: declined a sparse in-range block %v", lim, n, blk)
					}

					continue
				}

				if in != blk {
					t.Fatalf("limit %d case %d: input block modified", lim, n)
				}

				for i := range want {
					if g := got[(i/8)*stride+i%8]; g != want[i] {
						t.Fatalf("stride %d limit %d case %d: pixel %d got %d, want %d\nblock %v", stride, lim, n, i, g, want[i], blk)
					}
				}
			}

			t.Logf("stride %d limit %d: %d of 20000 blocks declined to the 32-bit path", stride, lim, declined)
		}
	}
}

// TestIdctAVX2DeclinesWithoutWriting checks that a block too wide for 16-bit
// intermediates leaves the output untouched and falls back to the 32-bit
// transform through idct.
func TestIdctAVX2DeclinesWithoutWriting(t *testing.T) {
	if !hasAVX2 {
		t.Skip("no AVX2")
	}

	var blk [64]int32
	for i := range blk {
		blk[i] = dequantLimit
	}

	out := make([]byte, 64)
	for i := range out {
		out[i] = 0xA5
	}

	if idctAVX2(&blk, out, 0, 8) {
		t.Fatal("accepted a block whose first pass overflows 16 bits")
	}

	for i, v := range out {
		if v != 0xA5 {
			t.Fatalf("declined block wrote pixel %d", i)
		}
	}

	want := make([]byte, 64)
	ref := blk
	idctSSE(&ref, want, 0, 8)

	idct(&blk, out, 0, 8)

	for i := range out {
		if out[i] != want[i] {
			t.Fatalf("pixel %d: got %d, want the SSE result %d", i, out[i], want[i])
		}
	}
}
