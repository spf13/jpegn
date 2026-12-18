//go:build !amd64 || noasm

package jpegn

// simdTiers lists the instruction sets this machine can run, widest last.
func simdTiers() []string { return []string{"native"} }

func setTier(string) {}

// idctTolerance is the largest per-sample difference allowed between idct and
// the scalar AAN transform; every path here is that transform.
func idctTolerance() int { return 0 }

// islowIDCT reports whether idct runs the ISLOW transform; it never does here.
func islowIDCT() bool { return false }
