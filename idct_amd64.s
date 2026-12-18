//go:build amd64 && !noasm

#include "textflag.h"

// This file provides the 8x8 inverse DCT for AMD64: an AVX2 implementation of
// the accurate integer (ISLOW) transform, and an SSE4.1 implementation of the
// AAN transform the pure Go fallback also uses. The SSE path covers CPUs
// without AVX2 and the rare block the AVX2 path declines.

// Macro to define a 256-bit YMM constant by broadcasting a 32-bit value.
#define CONST_YMM(name, val) \
DATA name<>+0(SB)/4, $val; \
DATA name<>+4(SB)/4, $val; \
DATA name<>+8(SB)/4, $val; \
DATA name<>+12(SB)/4, $val; \
DATA name<>+16(SB)/4, $val; \
DATA name<>+20(SB)/4, $val; \
DATA name<>+24(SB)/4, $val; \
DATA name<>+28(SB)/4, $val; \
GLOBL name<>(SB), RODATA|NOPTR, $32

// AAN constants for the SSE transform (scaled by 2^11).
CONST_YMM(const_w3, 2408)
CONST_YMM(const_w6, 1108)
CONST_YMM(const_w7, 565)

// Pre-computed combined constants for efficiency.
CONST_YMM(const_w1mw7, 2276) // w1-w7
CONST_YMM(const_w1pw7, 3406) // w1+w7
CONST_YMM(const_w3mw5, 799)  // w3-w5
CONST_YMM(const_w3pw5, 4017) // w3+w5
CONST_YMM(const_w2mw6, 1568) // w2-w6
CONST_YMM(const_w2pw6, 3784) // w2+w6

// Other constants for scaling, rounding, and level-shifting.
// const_128 is shared by the rotation rounding, Pass 1 rounding, and level shift.
CONST_YMM(const_181, 181)
CONST_YMM(const_128, 128)
CONST_YMM(const_4, 4)              // P2 intermediate rounding (for >> 3)
CONST_YMM(const_round_pass2, 8192) // P2 (colIdct) rounding for >> 14

// Mask to isolate AC coefficients by zeroing out the DC coefficient.
DATA mask_ac_coeffs<>+0(SB)/4, $0x00000000
DATA mask_ac_coeffs<>+4(SB)/4, $0xffffffff
DATA mask_ac_coeffs<>+8(SB)/4, $0xffffffff
DATA mask_ac_coeffs<>+12(SB)/4, $0xffffffff
DATA mask_ac_coeffs<>+16(SB)/4, $0xffffffff
DATA mask_ac_coeffs<>+20(SB)/4, $0xffffffff
DATA mask_ac_coeffs<>+24(SB)/4, $0xffffffff
DATA mask_ac_coeffs<>+28(SB)/4, $0xffffffff
GLOBL mask_ac_coeffs<>(SB), RODATA|NOPTR, $32

// The AVX2 IDCT is the accurate integer (ISLOW) Loeffler-Ligtenberg-Moschytz
// transform of the IJG reference decoder, with 13-bit constants and two extra
// bits of precision carried between the passes. For in-range coefficients the
// result is identical to libjpeg's jidctint.c and stays within IEEE 1180
// tolerance of the exact transform; the SSE and scalar paths use the AAN
// transform instead, and the two agree to within one level.
//
// Each 1-D pass works on eight points (columns in the first pass, rows in the
// second), four per 128-bit lane. A register holds one int16 pair per point,
// (in[k], in[k+4]), so a single VPMADDWD applies two constants to both
// inputs. The odd part's rotations are folded into one constant pair per
// input pair and output, which leaves the passes free of shuffles; the
// shuffles all sit in the transpose between the passes and the final one.

// VPMADDWD weights: each dword is two int16 constants for an (in[k], in[k+4])
// pair, low word first. FIX(x) = round(x * 2^13), low word first:
//   islow_e0 (in0,in4) -> tmp0 = (in0+in4) << 13
//   islow_e1 (in0,in4) -> tmp1 = (in0-in4) << 13
//   islow_e3 (in2,in6) -> tmp3 = in2*10703 + in6*4433
//   islow_e2 (in2,in6) -> tmp2 = in2*4433 - in6*10704
// The odd outputs o0-o3 (jidctint's final tmp0-tmp3) are each
// (in1,in5)·a + (in3,in7)·b, with a and b the summed jidctint weights:
//   o3 = in1*11363 + in5*6437  + in3*9633   + in7*2260
//   o2 = in1*9633  - in5*11362 - in3*2259   - in7*6436
//   o1 = in1*6437  + in5*2261  - in3*11362  + in7*9633
//   o0 = in1*2260  + in5*9633  - in3*6436   - in7*11363
CONST_YMM(islow_e0, 0x20002000)
CONST_YMM(islow_e1, 0xE0002000)
CONST_YMM(islow_e3, 0x115129CF)
CONST_YMM(islow_e2, 0xD6301151)
CONST_YMM(islow_o3a, 0x19252C63)
CONST_YMM(islow_o3b, 0x08D425A1)
CONST_YMM(islow_o2a, 0xD39E25A1)
CONST_YMM(islow_o2b, 0xE6DCF72D)
CONST_YMM(islow_o1a, 0x08D51925)
CONST_YMM(islow_o1b, 0x25A1D39E)
CONST_YMM(islow_o0a, 0x25A108D4)
CONST_YMM(islow_o0b, 0xD39DE6DC)

// Pass 1 rounds before dropping 11 bits; pass 2 rounds, adds the +128 level
// shift, and drops 18 bits.
CONST_YMM(islow_round1, 0x00000400)
CONST_YMM(islow_round2, 0x02020000)

// Selects the low int16 of each dword.
CONST_YMM(islow_lo16, 0x0000FFFF)

// A coefficient or first-pass value at or above 2^14 in magnitude is outside
// what valid streams produce; such a block takes the 32-bit path.
CONST_YMM(islow_range32, 0xFFFFC000)
CONST_YMM(islow_range16, 0xC000C000)

// Gathers each lane's 4x4 byte tile from column-major to row-major order.
DATA islow_rowshuf<>+0(SB)/4, $0x0C080400
DATA islow_rowshuf<>+4(SB)/4, $0x0D090501
DATA islow_rowshuf<>+8(SB)/4, $0x0E0A0602
DATA islow_rowshuf<>+12(SB)/4, $0x0F0B0703
DATA islow_rowshuf<>+16(SB)/4, $0x0C080400
DATA islow_rowshuf<>+20(SB)/4, $0x0D090501
DATA islow_rowshuf<>+24(SB)/4, $0x0E0A0602
DATA islow_rowshuf<>+28(SB)/4, $0x0F0B0703
GLOBL islow_rowshuf<>(SB), RODATA|NOPTR, $32

// ISLOW_PASS runs one 1-D IDCT. Y0-Y3 hold the int16 pairs (in0,in4),
// (in1,in5), (in2,in6), (in3,in7) for eight points; on return Y0-Y7 hold
// out0-out7 as int32, descaled by SHIFT. Clobbers Y8-Y14.
#define ISLOW_PASS(round, shift) \
	VPMADDWD islow_e0<>(SB), Y0, Y4;  \
	VPMADDWD islow_e1<>(SB), Y0, Y5;  \
	VPADDD   round, Y4, Y4;           \
	VPADDD   round, Y5, Y5;           \
	VPMADDWD islow_e3<>(SB), Y2, Y6;  \
	VPMADDWD islow_e2<>(SB), Y2, Y7;  \
	VPADDD   Y6, Y4, Y8; \
	VPSUBD   Y6, Y4, Y4; \
	VPADDD   Y7, Y5, Y9; \
	VPSUBD   Y7, Y5, Y5; \
	VPMADDWD islow_o3a<>(SB), Y1, Y10; \
	VPMADDWD islow_o3b<>(SB), Y3, Y11; \
	VPADDD   Y11, Y10, Y10; \
	VPMADDWD islow_o2a<>(SB), Y1, Y11; \
	VPMADDWD islow_o2b<>(SB), Y3, Y12; \
	VPADDD   Y12, Y11, Y11; \
	VPMADDWD islow_o1a<>(SB), Y1, Y12; \
	VPMADDWD islow_o1b<>(SB), Y3, Y13; \
	VPADDD   Y13, Y12, Y12; \
	VPMADDWD islow_o0a<>(SB), Y1, Y13; \
	VPMADDWD islow_o0b<>(SB), Y3, Y14; \
	VPADDD   Y14, Y13, Y13; \
	VPADDD   Y10, Y8, Y0;             \
	VPSUBD   Y10, Y8, Y7;             \
	VPADDD   Y11, Y9, Y1;             \
	VPSUBD   Y11, Y9, Y6;             \
	VPADDD   Y12, Y5, Y2;             \
	VPSUBD   Y12, Y5, Y5;             \
	VPADDD   Y13, Y4, Y3;             \
	VPSUBD   Y13, Y4, Y4;             \
	VPSRAD   $shift, Y0, Y0;          \
	VPSRAD   $shift, Y1, Y1;          \
	VPSRAD   $shift, Y2, Y2;          \
	VPSRAD   $shift, Y3, Y3;          \
	VPSRAD   $shift, Y4, Y4;          \
	VPSRAD   $shift, Y5, Y5;          \
	VPSRAD   $shift, Y6, Y6;          \
	VPSRAD   $shift, Y7, Y7

// ISLOW_PAIR builds the (row K, row K+4) pairs of the coefficient block at SI
// in DST: the low word from row K, the high word read two bytes early from
// row K+4 so its low half lands in place. Y15 holds islow_lo16.
#define ISLOW_PAIR(k, dst) \
	VPAND  (k*32)(SI), Y15, Y8;          \
	VPANDN (k*32+126)(SI), Y15, Y9;      \
	VPOR   Y9, Y8, dst

// func idctAVX2(in *[64]int32, out []byte, offset int, stride int) bool
//
// idctAVX2 reports false, without writing, for a block whose coefficients or
// first-pass results reach 2^14 in magnitude; the caller then runs a 32-bit
// transform. Valid 8-bit streams never produce such a block.
TEXT ·idctAVX2(SB), NOSPLIT, $0-49
	MOVQ in+0(FP), SI
	MOVQ out_base+8(FP), DI
	ADDQ offset+32(FP), DI
	MOVQ stride+40(FP), CX

	// OR together the magnitudes of the AC coefficients, and separately of
	// the first row, which holds DC.
	VPABSD 32(SI), Y0
	VPABSD 64(SI), Y1
	VPABSD 96(SI), Y2
	VPABSD 128(SI), Y3
	VPABSD 160(SI), Y4
	VPABSD 192(SI), Y5
	VPABSD 224(SI), Y6
	VPABSD 0(SI), Y7
	VPOR   Y1, Y0, Y0
	VPOR   Y3, Y2, Y2
	VPOR   Y5, Y4, Y4
	VPOR   Y2, Y0, Y0
	VPOR   Y6, Y4, Y4
	VPOR   Y4, Y0, Y0
	VPOR   Y7, Y0, Y1

	// A block with only a DC coefficient decodes to a constant tile.
	VPAND  mask_ac_coeffs<>(SB), Y7, Y3
	VPOR   Y3, Y0, Y0
	VPTEST Y0, Y0
	JZ     islow_dc

	VPTEST islow_range32<>(SB), Y1
	JNZ    islow_wide

	VMOVDQU islow_lo16<>(SB), Y15
	ISLOW_PAIR(0, Y0)
	ISLOW_PAIR(1, Y1)
	ISLOW_PAIR(2, Y2)
	ISLOW_PAIR(3, Y3)

	ISLOW_PASS(islow_round1<>(SB), 11)

	// Pack the eight intermediate rows to int16, two per register:
	// [r0 c0-3, r1 c0-3 | r0 c4-7, r1 c4-7], and so on.
	VPACKSSDW Y1, Y0, Y0
	VPACKSSDW Y3, Y2, Y2
	VPACKSSDW Y5, Y4, Y4
	VPACKSSDW Y7, Y6, Y6

	VPABSW Y0, Y8
	VPABSW Y2, Y9
	VPABSW Y4, Y10
	VPABSW Y6, Y11
	VPOR   Y9, Y8, Y8
	VPOR   Y11, Y10, Y10
	VPOR   Y10, Y8, Y8
	VPTEST islow_range16<>(SB), Y8
	JNZ    islow_wide

	// Transpose to second-pass pairs: rows 0-3 in the low lane, 4-7 in the
	// high, each dword holding (c[k], c[k+4]) of one row.
	VPERM2I128  $0x20, Y4, Y0, Y8 // r0,r1 | r4,r5, columns 0-3
	VPERM2I128  $0x31, Y4, Y0, Y9 // columns 4-7
	VPERM2I128  $0x20, Y6, Y2, Y10
	VPERM2I128  $0x31, Y6, Y2, Y11
	VPUNPCKLWD  Y9, Y8, Y0        // row 0 | row 4
	VPUNPCKHWD  Y9, Y8, Y1        // row 1 | row 5
	VPUNPCKLWD  Y11, Y10, Y2      // row 2 | row 6
	VPUNPCKHWD  Y11, Y10, Y3      // row 3 | row 7
	VPUNPCKLDQ  Y1, Y0, Y4
	VPUNPCKHDQ  Y1, Y0, Y5
	VPUNPCKLDQ  Y3, Y2, Y6
	VPUNPCKHDQ  Y3, Y2, Y7
	VPUNPCKLQDQ Y6, Y4, Y0
	VPUNPCKHQDQ Y6, Y4, Y1
	VPUNPCKLQDQ Y7, Y5, Y2
	VPUNPCKHQDQ Y7, Y5, Y3

	ISLOW_PASS(islow_round2<>(SB), 18)

	// Y0-Y7 hold columns 0-7, rows 0-3 | 4-7. Clamp to bytes, transpose
	// each lane's 4x4 tiles, and interleave the two column halves into rows.
	VPACKSSDW  Y1, Y0, Y0
	VPACKSSDW  Y3, Y2, Y2
	VPACKSSDW  Y5, Y4, Y4
	VPACKSSDW  Y7, Y6, Y6
	VPACKUSWB  Y2, Y0, Y0 // columns 0-3
	VPACKUSWB  Y6, Y4, Y4 // columns 4-7
	VPSHUFB    islow_rowshuf<>(SB), Y0, Y0
	VPSHUFB    islow_rowshuf<>(SB), Y4, Y4
	VPUNPCKLDQ Y4, Y0, Y1 // rows 0, 1 | 4, 5
	VPUNPCKHDQ Y4, Y0, Y2 // rows 2, 3 | 6, 7

	LEAQ (CX)(CX*2), R9  // 3 * stride
	LEAQ (DI)(CX*4), R10 // row 4

	VEXTRACTI128 $1, Y1, X3
	VEXTRACTI128 $1, Y2, X4
	VMOVQ        X1, (DI)
	VMOVHPS      X1, (DI)(CX*1)
	VMOVQ        X2, (DI)(CX*2)
	VMOVHPS      X2, (DI)(R9*1)
	VMOVQ        X3, (R10)
	VMOVHPS      X3, (R10)(CX*1)
	VMOVQ        X4, (R10)(CX*2)
	VMOVHPS      X4, (R10)(R9*1)

	VZEROUPPER
	MOVB $1, ret+48(FP)
	RET

islow_dc:
	// clip(((dc << 3) + 32) >> 6 + 128), the value every path agrees on.
	MOVL (SI), AX
	SHLL $3, AX
	ADDL $32, AX
	SARL $6, AX
	ADDL $128, AX

	XORL    DX, DX
	CMPL    AX, DX
	CMOVLLT DX, AX
	MOVL    $255, DX
	CMPL    AX, DX
	CMOVLGT DX, AX

	VMOVD        AX, X0
	VPBROADCASTB X0, X0

	LEAQ (CX)(CX*2), R9
	LEAQ (DI)(CX*4), R10

	VMOVQ X0, (DI)
	VMOVQ X0, (DI)(CX*1)
	VMOVQ X0, (DI)(CX*2)
	VMOVQ X0, (DI)(R9*1)
	VMOVQ X0, (R10)
	VMOVQ X0, (R10)(CX*1)
	VMOVQ X0, (R10)(CX*2)
	VMOVQ X0, (R10)(R9*1)

	VZEROUPPER
	MOVB $1, ret+48(FP)
	RET

islow_wide:
	VZEROUPPER
	MOVB $0, ret+48(FP)
	RET

// Transpose a 4x4 block of dwords held in A-D, clobbering T0-T3.
#define TRANSPOSE4(a, b, c, d, t0, t1, t2, t3) \
	MOVOU      a, t0;   \
	PUNPCKLLQ  b, t0;   \
	MOVOU      c, t1;   \
	PUNPCKLLQ  d, t1;   \
	MOVOU      a, t2;   \
	PUNPCKHLQ  b, t2;   \
	MOVOU      c, t3;   \
	PUNPCKHLQ  d, t3;   \
	MOVOU      t0, a;   \
	PUNPCKLQDQ t1, a;   \
	MOVOU      t0, b;   \
	PUNPCKHQDQ t1, b;   \
	MOVOU      t2, c;   \
	PUNPCKLQDQ t3, c;   \
	MOVOU      t2, d;   \
	PUNPCKHQDQ t3, d

// DST = SRC - (CONST * DST).
#define MULSUB(cnst, src, dst, tmp) \
	MOVOU  dst, tmp;    \
	PMULLD cnst, tmp;   \
	MOVOU  src, dst;    \
	PSUBL  tmp, dst

// Stages 3 and 4, the rotation and the output sums, leaving the eight
// unshifted results in X0-X7. Consumes X0-X8 and clobbers X9-X15.
#define IDCT_STAGE34() \
	MOVOU  X1, X9;                  \
	PADDL  X5, X9;                  \
	MOVOU  X1, X4;                  \
	PSUBL  X5, X4;                  \
	MOVOU  X7, X10;                 \
	PADDL  X3, X10;                 \
	MOVOU  X7, X11;                 \
	PSUBL  X3, X11;                 \
	MOVOU  X8, X12;                 \
	PADDL  X2, X12;                 \
	MOVOU  X8, X13;                 \
	PSUBL  X2, X13;                 \
	MOVOU  X0, X14;                 \
	PADDL  X6, X14;                 \
	MOVOU  X0, X15;                 \
	PSUBL  X6, X15;                 \
	MOVOU  X4, X0;                  \
	PADDL  X11, X0;                 \
	PMULLD const_181<>(SB), X0;     \
	PADDL  const_128<>(SB), X0;     \
	PSRAL  $8, X0;                  \
	PSUBL  X11, X4;                 \
	PMULLD const_181<>(SB), X4;     \
	PADDL  const_128<>(SB), X4;     \
	PSRAL  $8, X4;                  \
	MOVOU  X0, X11;                 \
	MOVOU  X4, X8;                  \
	MOVOU  X12, X0;                 \
	PADDL  X9, X0;                  \
	MOVOU  X14, X1;                 \
	PADDL  X11, X1;                 \
	MOVOU  X15, X2;                 \
	PADDL  X8, X2;                  \
	MOVOU  X13, X3;                 \
	PADDL  X10, X3;                 \
	MOVOU  X13, X4;                 \
	PSUBL  X10, X4;                 \
	MOVOU  X15, X5;                 \
	PSUBL  X8, X5;                  \
	MOVOU  X14, X6;                 \
	PSUBL  X11, X6;                 \
	MOVOU  X12, X7;                 \
	PSUBL  X9, X7

// Row pass. X0-X7 hold frequencies 0-7; the results replace them.
#define IDCT_PASS1() \
	PSLLL  $11, X4;                            \
	PSLLL  $11, X0;                            \
	PADDL  const_128<>(SB), X0;                \
	MOVOU  X1, X8;                             \
	PADDL  X7, X8;                             \
	PMULLD const_w7<>(SB), X8;                 \
	MOVOU  X5, X9;                             \
	PADDL  X3, X9;                             \
	PMULLD const_w3<>(SB), X9;                 \
	PMULLD const_w1mw7<>(SB), X1;              \
	PADDL  X8, X1;                             \
	MULSUB(const_w1pw7<>(SB), X8, X7, X10);    \
	MULSUB(const_w3mw5<>(SB), X9, X5, X10);    \
	MULSUB(const_w3pw5<>(SB), X9, X3, X10);    \
	MOVOU  X0, X8;                             \
	PADDL  X4, X8;                             \
	PSUBL  X4, X0;                             \
	MOVOU  X6, X9;                             \
	PADDL  X2, X9;                             \
	PMULLD const_w6<>(SB), X9;                 \
	MULSUB(const_w2pw6<>(SB), X9, X6, X10);    \
	PMULLD const_w2mw6<>(SB), X2;              \
	PADDL  X9, X2;                             \
	IDCT_STAGE34();                            \
	PSRAL  $8, X0;                             \
	PSRAL  $8, X1;                             \
	PSRAL  $8, X2;                             \
	PSRAL  $8, X3;                             \
	PSRAL  $8, X4;                             \
	PSRAL  $8, X5;                             \
	PSRAL  $8, X6;                             \
	PSRAL  $8, X7

// Column pass. X0-X7 hold the intermediate rows; the results replace them.
#define IDCT_PASS2() \
	PSLLL  $8, X4;                             \
	PSLLL  $8, X0;                             \
	PADDL  const_round_pass2<>(SB), X0;        \
	MOVOU  X1, X8;                             \
	PADDL  X7, X8;                             \
	PMULLD const_w7<>(SB), X8;                 \
	PADDL  const_4<>(SB), X8;                  \
	MOVOU  X5, X9;                             \
	PADDL  X3, X9;                             \
	PMULLD const_w3<>(SB), X9;                 \
	PADDL  const_4<>(SB), X9;                  \
	PMULLD const_w1mw7<>(SB), X1;              \
	PADDL  X8, X1;                             \
	PSRAL  $3, X1;                             \
	MULSUB(const_w1pw7<>(SB), X8, X7, X10);    \
	PSRAL  $3, X7;                             \
	MULSUB(const_w3mw5<>(SB), X9, X5, X10);    \
	PSRAL  $3, X5;                             \
	MULSUB(const_w3pw5<>(SB), X9, X3, X10);    \
	PSRAL  $3, X3;                             \
	MOVOU  X0, X8;                             \
	PADDL  X4, X8;                             \
	PSUBL  X4, X0;                             \
	MOVOU  X6, X9;                             \
	PADDL  X2, X9;                             \
	PMULLD const_w6<>(SB), X9;                 \
	PADDL  const_4<>(SB), X9;                  \
	MULSUB(const_w2pw6<>(SB), X9, X6, X10);    \
	PSRAL  $3, X6;                             \
	PMULLD const_w2mw6<>(SB), X2;              \
	PADDL  X9, X2;                             \
	PSRAL  $3, X2;                             \
	IDCT_STAGE34();                            \
	PSRAL  $14, X0;                            \
	PADDL  const_128<>(SB), X0;                \
	PSRAL  $14, X1;                            \
	PADDL  const_128<>(SB), X1;                \
	PSRAL  $14, X2;                            \
	PADDL  const_128<>(SB), X2;                \
	PSRAL  $14, X3;                            \
	PADDL  const_128<>(SB), X3;                \
	PSRAL  $14, X4;                            \
	PADDL  const_128<>(SB), X4;                \
	PSRAL  $14, X5;                            \
	PADDL  const_128<>(SB), X5;                \
	PSRAL  $14, X6;                            \
	PADDL  const_128<>(SB), X6;                \
	PSRAL  $14, X7;                            \
	PADDL  const_128<>(SB), X7

// Row pass over the four rows at IN(SI), written row-major to OUT(SP).
#define IDCT_ROWS(in, out) \
	MOVOU (in+0)(SI), X0;                         \
	MOVOU (in+32)(SI), X1;                        \
	MOVOU (in+64)(SI), X2;                        \
	MOVOU (in+96)(SI), X3;                        \
	MOVOU (in+16)(SI), X4;                        \
	MOVOU (in+48)(SI), X5;                        \
	MOVOU (in+80)(SI), X6;                        \
	MOVOU (in+112)(SI), X7;                       \
	TRANSPOSE4(X0, X1, X2, X3, X8, X9, X10, X11); \
	TRANSPOSE4(X4, X5, X6, X7, X8, X9, X10, X11); \
	IDCT_PASS1();                                 \
	TRANSPOSE4(X0, X1, X2, X3, X8, X9, X10, X11); \
	TRANSPOSE4(X4, X5, X6, X7, X8, X9, X10, X11); \
	MOVOU X0, (out+0)(SP);                        \
	MOVOU X4, (out+16)(SP);                       \
	MOVOU X1, (out+32)(SP);                       \
	MOVOU X5, (out+48)(SP);                       \
	MOVOU X2, (out+64)(SP);                       \
	MOVOU X6, (out+80)(SP);                       \
	MOVOU X3, (out+96)(SP);                       \
	MOVOU X7, (out+112)(SP)

// Load the four columns at OFF(SP) into X0-X7.
#define IDCT_LOADCOLS(off) \
	MOVOU (off+0)(SP), X0;   \
	MOVOU (off+32)(SP), X1;  \
	MOVOU (off+64)(SP), X2;  \
	MOVOU (off+96)(SP), X3;  \
	MOVOU (off+128)(SP), X4; \
	MOVOU (off+160)(SP), X5; \
	MOVOU (off+192)(SP), X6; \
	MOVOU (off+224)(SP), X7

// Clip row REG against the low half at OFF(SP) and store eight bytes at DI.
#define IDCT_STORE(off, reg) \
	MOVOU    (off)(SP), X8; \
	PACKSSLW reg, X8;       \
	PACKUSWB X8, X8;        \
	MOVQ     X8, (DI);      \
	ADDQ     CX, DI

// func idctSSE(in *[64]int32, out []byte, offset int, stride int)
TEXT ·idctSSE(SB), NOSPLIT, $256-48
	MOVQ in+0(FP), SI
	MOVQ out_base+8(FP), DI
	MOVQ offset+32(FP), R8
	MOVQ stride+40(FP), CX
	ADDQ R8, DI

	MOVOU 0(SI), X0
	PAND  mask_ac_coeffs<>(SB), X0
	MOVOU 16(SI), X1
	POR   X1, X0
	MOVOU 32(SI), X1
	POR   X1, X0
	MOVOU 48(SI), X1
	POR   X1, X0
	MOVOU 64(SI), X1
	POR   X1, X0
	MOVOU 80(SI), X1
	POR   X1, X0
	MOVOU 96(SI), X1
	POR   X1, X0
	MOVOU 112(SI), X1
	POR   X1, X0
	MOVOU 128(SI), X1
	POR   X1, X0
	MOVOU 144(SI), X1
	POR   X1, X0
	MOVOU 160(SI), X1
	POR   X1, X0
	MOVOU 176(SI), X1
	POR   X1, X0
	MOVOU 192(SI), X1
	POR   X1, X0
	MOVOU 208(SI), X1
	POR   X1, X0
	MOVOU 224(SI), X1
	POR   X1, X0
	MOVOU 240(SI), X1
	POR   X1, X0

	PTEST X0, X0
	JZ    sse_dc_only

	IDCT_ROWS(0, 0)
	IDCT_ROWS(128, 128)

	IDCT_LOADCOLS(0)
	IDCT_PASS2()
	MOVOU X0, 0(SP)
	MOVOU X1, 32(SP)
	MOVOU X2, 64(SP)
	MOVOU X3, 96(SP)
	MOVOU X4, 128(SP)
	MOVOU X5, 160(SP)
	MOVOU X6, 192(SP)
	MOVOU X7, 224(SP)

	IDCT_LOADCOLS(16)
	IDCT_PASS2()

	IDCT_STORE(0, X0)
	IDCT_STORE(32, X1)
	IDCT_STORE(64, X2)
	IDCT_STORE(96, X3)
	IDCT_STORE(128, X4)
	IDCT_STORE(160, X5)
	IDCT_STORE(192, X6)
	IDCT_STORE(224, X7)

	RET

sse_dc_only:
	MOVL (SI), AX
	SHLL $3, AX
	ADDL $32, AX
	SARL $6, AX
	ADDL $128, AX

	XORL    DX, DX
	CMPL    AX, DX
	CMOVLLT DX, AX
	MOVL    $255, DX
	CMPL    AX, DX
	CMOVLGT DX, AX

	MOVL   AX, X0
	PXOR   X1, X1
	PSHUFB X1, X0

	MOVQ X0, (DI)
	ADDQ CX, DI
	MOVQ X0, (DI)
	ADDQ CX, DI
	MOVQ X0, (DI)
	ADDQ CX, DI
	MOVQ X0, (DI)
	ADDQ CX, DI
	MOVQ X0, (DI)
	ADDQ CX, DI
	MOVQ X0, (DI)
	ADDQ CX, DI
	MOVQ X0, (DI)
	ADDQ CX, DI
	MOVQ X0, (DI)

	RET
