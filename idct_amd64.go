//go:build amd64 && !noasm

package jpegn

// idctAVX2 runs the 16-bit ISLOW transform. It reports false, writing
// nothing, when the block's coefficients are too large for 16-bit
// intermediates; valid streams never produce such a block.
//
//go:noescape
func idctAVX2(in *[64]int32, out []byte, offset int, stride int) bool

//go:noescape
func idctSSE(in *[64]int32, out []byte, offset int, stride int)

// idct uses the optimized assembly implementation on AMD64.
func idct(blk *[64]int32, out []byte, outOffset int, stride int) {
	// Bounds check for safety before calling assembly. The assembly implementation assumes valid pointers.
	// We need enough space for 8 rows: outOffset + 7*stride + 8 bytes.
	if len(out) > 0 && outOffset >= 0 && stride > 0 && len(out)-outOffset >= 7*stride+8 {
		if hasAVX2 && idctAVX2(blk, out, outOffset, stride) {
			return
		}

		// SSE4.1 is implied by AVX2, so it also covers the blocks the AVX2
		// transform declines.
		if hasSSE4 {
			idctSSE(blk, out, outOffset, stride)

			return
		}
	}

	// Fallback to pure Go if bounds check fails (e.g., corrupted JPEG dimensions/offsets).
	idctIterative(blk, out, outOffset, stride)
}
