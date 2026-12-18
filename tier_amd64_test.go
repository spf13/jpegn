//go:build amd64 && !noasm

package jpegn

// simdTiers lists the instruction sets this machine can run, widest last.
func simdTiers() []string {
	tiers := []string{"scalar"}

	if hasSSE4 {
		tiers = append(tiers, "sse")
	}

	if hasAVX2 {
		tiers = append(tiers, "avx2")
	}

	return tiers
}

func setTier(name string) {
	hasAVX2 = name == "avx2"
	hasSSE4 = name == "avx2" || name == "sse"
}

// idctTolerance is the largest per-sample difference allowed between idct and
// the scalar AAN transform: the AVX2 tier runs the ISLOW transform, which
// agrees with it to within the IEEE 1180 peak error of one level.
func idctTolerance() int {
	if hasAVX2 {
		return 1
	}

	return 0
}

// islowIDCT reports whether idct runs the ISLOW transform, which only the
// AVX2 path implements.
func islowIDCT() bool { return hasAVX2 }
