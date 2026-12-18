package jpegn

import (
	"encoding/binary"
	"math/bits"
)

// Entropy Decoding

// getHuffSymbol decodes a Huffman symbol from the bitstream without reading
// subsequent value bits. It returns 0 (EOB) if no valid code is found.
func (d *decoder) getHuffSymbol(t *huffTable) int {
	if d.bufBits < 16 && !d.markerHit {
		d.showBits(16)
	}

	var look uint32
	if d.bufBits >= 16 {
		look = uint32((d.buf >> (d.bufBits - 16)) & 0xFFFF)
	} else if d.bufBits > 0 {
		sh := uint(16 - d.bufBits)
		look = uint32(((d.buf << sh) | ((uint64(1) << sh) - 1)) & 0xFFFF)
	} else {
		return 0
	}

	var huffBits int
	var huffCode uint8
	if e := t.lut[look>>8]; e != 0 {
		huffBits = int(e & 0xFF)
		huffCode = uint8(e >> 8)
	} else {
		var ok bool
		huffBits, huffCode, ok = t.decodeLong(look)
		if !ok {
			return 0
		}
	}

	if d.bufBits < huffBits {
		return 0
	}

	d.bufBits -= huffBits

	return int(huffCode)
}

// dequantLimit caps a dequantized coefficient; valid 8-bit images stay under 1024.
const dequantLimit = 1 << 13

// dequant scales a coefficient by its quantization factor, saturating.
func dequant(v int, q uint16) int32 {
	// Branchless saturation: valid 8-bit coefficients almost never clamp, so a
	// predictable branch would still mispredict on the ones that do.
	return int32(max(-dequantLimit, min(dequantLimit, int64(v)*int64(q))))
}

// decodeBlock decodes a single 8x8 block of a component (Baseline).
// This involves entropy decoding of DC and AC coefficients, dequantization, and applying the IDCT.
func (d *decoder) decodeBlock(c *component, outOffset int) {
	var code uint8
	var value int

	// Alternate between two scratch blocks and clear the one the previous
	// block's IDCT did not read, so this store never waits on those loads.
	blk := &d.block
	if d.blkToggle {
		blk = &d.blockAlt
	}
	d.blkToggle = !d.blkToggle

	*blk = [64]int32{}

	// Cache pointers to tables used in the loop.
	// Quantization table is stored in natural order (row-major), not zigzag.
	qt := d.qtab[c.qtSel]
	dcHuff := d.dcHuff[c.dcTabSel]
	acHuff := d.acHuff[c.acTabSel]

	// Decode DC coefficient. The fused table covers codes that, with their
	// magnitude bits, fit in one fastDCBits window; anything else (a longer
	// code, a short buffer) falls back to the full VLC path.
	value = 0

	if bits := d.bufBits; bits >= fastDCBits {
		if e := dcHuff.fastDC[(d.buf>>uint(bits-fastDCBits))&(1<<fastDCBits-1)]; e != 0 {
			bits -= int(e & 15)
			d.bufBits = bits
			value = int(e>>4) - 128
		} else {
			value = d.getVLC(dcHuff, nil)
		}
	} else {
		value = d.getVLC(dcHuff, nil)
	}
	// Note: Baseline scans should generally not hit markers during getVLC unexpectedly.
	// If they do, we might proceed with potentially corrupted data if d.markerHit isn't checked here.

	c.dcPred += value
	blk[0] = dequant(c.dcPred, qt[0])

	// Decode AC coefficients.
	coef := 1 // coef is the zigzag index.

	// The bit buffer lives in locals across the loop: a symbol reads it up to
	// three times, and only a refill or a long code needs the decoder fields.
	buf, bits := d.buf, d.bufBits

	for coef <= 63 {
		if bits < 16 && !d.markerHit {
			// Inline refill: a 4-byte word without a 0xFF byte is the common
			// case, and it lands in the buffer exactly as showBits would.
			buf &= (uint64(1) << uint(bits)) - 1

			if d.size >= 4 {
				if v := binary.BigEndian.Uint32(d.jpegData[d.pos:]); (^v-0x01010101)&v&0x80808080 == 0 {
					buf = buf<<32 | uint64(v)
					bits += 32
					d.pos += 4
					d.size -= 4
				}
			}

			// Stuffed bytes, a marker, or a short tail still need the full
			// path, which also re-checks the buffer before appending.
			if bits < 16 {
				d.buf, d.bufBits = buf, bits
				d.showBits(16)
				buf, bits = d.buf, d.bufBits
			}
		}

		var e int16
		if bits >= fastACBits {
			e = acHuff.fastAC[(buf>>uint(bits-fastACBits))&(1<<fastACBits-1)]
		}

		if e != 0 {
			bits -= int(e & 15)

			if e>>8 == 0 {
				// The fused table also carries EOB and ZRL: neither has
				// magnitude bits, so a zero value with run 0 ends the block
				// and run 15 skips sixteen zeros.
				run := int(e>>4) & 15
				if run == 15 {
					coef += 16

					continue
				}

				if run != 0 {
					d.buf, d.bufBits = buf, bits
					d.panic(ErrSyntax)
				}

				break
			}

			coef += int(e>>4) & 15
			value = int(e >> 8)
		} else {
			d.buf, d.bufBits = buf, bits
			value = d.getVLC(acHuff, &code)
			buf, bits = d.buf, d.bufBits

			if code == 0 { // EOB (also handles graceful termination at EOF)
				break
			}

			if (code & 0x0F) == 0 {
				if code != 0xF0 { // ZRL
					d.panic(ErrSyntax)
				}
				coef += 16

				continue
			}

			coef += int(code >> 4) // Skip run of zeros.
		}

		if coef > 63 {
			d.panic(ErrSyntax)
		}

		// Map zigzag index to natural index.
		naturalIndex := zz[coef]

		// Dequantize using the natural index.
		blk[naturalIndex] = dequant(value, qt[naturalIndex])

		coef++
	}

	d.buf, d.bufBits = buf, bits

	// A block whose only non-zero coefficient is DC decodes to a constant
	// 8x8 tile, so fill it directly instead of running the full IDCT. Both
	// the assembly and the scalar IDCT agree on this value for such a block.
	if coef == 1 && d.scaleDenom == 1 && len(c.pixels) > 0 && outOffset >= 0 &&
		outOffset < len(c.pixels) && len(c.pixels)-outOffset >= 7*c.stride+8 {
		v := uint64(clamp(((blk[0]<<3)+32)>>6 + 128))
		v |= v << 8
		v |= v << 16
		v |= v << 32

		out := c.pixels[outOffset:]
		for y := 0; y < 8; y++ {
			binary.LittleEndian.PutUint64(out[y*c.stride:], v)
		}

		return
	}

	// Perform IDCT (in-place into the output pixel buffer).
	// Use scaled IDCT if scaling is enabled
	idctScaled(blk, c.pixels, outOffset, c.stride, d.scaleDenom)
}

// decodeScan decodes the image scan data. It dispatches to the baseline or progressive decoder.
// Handles panics from the hot path.
func (d *decoder) decodeScan() (err error) {
	// Recovery for panics in the hot path (getVLC, decodeBlock, progressive logic).
	defer func() {
		if r := recover(); r != nil {
			if de, ok := r.(errDecode); ok {
				err = de.error
			} else {
				// Propagate other panics
				panic(r)
			}
		}
	}()

	// decodeScanInternal parses the header and calls the appropriate baseline or progressive loop.
	return d.decodeScanInternal()
}

// scanParams is what an SOS header says about its scan.
type scanParams struct {
	n              int
	comp           [4]int
	ss, se, ah, al int
}

// decodeScanInternal handles the parsing of the SOS header and the main decoding loop.
func (d *decoder) decodeScanInternal() error {
	p, err := d.scanHeader()
	if err != nil {
		return err
	}

	return d.decodeScanBody(p)
}

// scanHeader parses an SOS header and leaves the bit reader at its entropy-coded data.
func (d *decoder) scanHeader() (scanParams, error) {
	// A SOF9 frame carrying Huffman tables is mislabelled and decodes fine, but
	// one without them is genuinely arithmetic coded and would come out as noise.
	if d.isArith && !d.sawDHT {
		return scanParams{}, ErrUnsupported
	}

	if err := d.decodeLength(); err != nil {
		return scanParams{}, err
	}

	if d.size < 1 {
		return scanParams{}, ErrSyntax
	}

	nCompScan := int(d.jpegData[d.pos])
	if d.length < (4+2*nCompScan) || nCompScan < 1 || nCompScan > 4 {
		return scanParams{}, ErrSyntax
	}

	// The fixed SOS header (count + 2 bytes/component + ss/se/ah/al) must be
	// present, not merely declared, before indexing into it.
	if d.size < 4+2*nCompScan {
		return scanParams{}, ErrSyntax
	}

	if err := d.skip(1); err != nil {
		return scanParams{}, err
	}

	qtNeeded := 0
	var scanComp [4]int

	for i := 0; i < nCompScan; i++ {
		scanID := int(d.jpegData[d.pos])

		found := false

		for j := 0; j < d.ncomp; j++ {
			if d.comp[j].id == scanID {
				c := &d.comp[j]
				scanComp[i] = j
				qtNeeded |= 1 << c.qtSel

				c.dcTabSel = int(d.jpegData[d.pos+1]) >> 4
				c.acTabSel = int(d.jpegData[d.pos+1]) & 0x0F

				if c.dcTabSel > 3 || c.acTabSel > 3 {
					return scanParams{}, ErrSyntax
				}

				found = true

				break
			}
		}

		if !found {
			return scanParams{}, ErrSyntax
		}

		if err := d.skip(2); err != nil {
			return scanParams{}, err
		}
	}

	if (qtNeeded &^ d.qtAvail) != 0 {
		return scanParams{}, ErrSyntax
	}

	ss := int(d.jpegData[d.pos])
	se := int(d.jpegData[d.pos+1])
	ah := int(d.jpegData[d.pos+2]) >> 4
	al := int(d.jpegData[d.pos+2]) & 0x0F

	if err := d.skip(d.length); err != nil {
		return scanParams{}, err
	}

	d.buf = 0
	d.bufBits = 0
	d.markerHit = false

	// Reset EOB run at the start of each scan, as required by the standard (Annex G.2.3).
	// This prevents excessive EOB runs from carrying over between scans.
	d.eobRun = 0

	return scanParams{n: nCompScan, comp: scanComp, ss: ss, se: se, ah: ah, al: al}, nil
}

// decodeScanBody decodes the entropy-coded data of a scan whose header p describes.
func (d *decoder) decodeScanBody(p scanParams) error {
	nCompScan, scanComp, ss, se, ah, al := p.n, p.comp, p.ss, p.se, p.ah, p.al

	if d.isBaseline {
		if ss != 0 || se != 63 || ah != 0 || al != 0 {
			return ErrUnsupported
		}

		return d.decodeScanBaseline(nCompScan, scanComp)
	}

	if ss > se || se > 63 {
		return ErrSyntax
	}

	if ah > 13 || al > 13 {
		return ErrSyntax
	}

	isDC := ss == 0
	if isDC {
		if se != 0 {
			return ErrSyntax
		}
	} else if nCompScan > 1 {
		return ErrSyntax
	}

	if isDC {
		return d.decodeScanProgressiveDC(nCompScan, scanComp, ah, al)
	}

	return d.decodeScanProgressiveAC(nCompScan, scanComp, ss, se, ah, al)
}

// decodeScanProgressiveDC handles progressive DC scans
func (d *decoder) decodeScanProgressiveDC(nCompScan int, scanComp [4]int, ah, al int) error {
	// Initialize restart interval counters
	rstCount := d.rstInterval
	nextRst := 0

	// Reset DC predictors for first pass
	if ah == 0 {
		for i := 0; i < nCompScan; i++ {
			d.comp[scanComp[i]].dcPred = 0
		}
	}

	blocksProcessed := 0

	// Single-component (non-interleaved) DC progressive scan path
	if nCompScan == 1 {
		compIndex := scanComp[0]
		c := &d.comp[compIndex]

		// Non-interleaved: iterate the true block raster (no MCU padding),
		// addressing the buffer with the nBlocksX stride.
	dcBlocks:
		for by := 0; by < c.blocksPerCol; by++ {
			for bx := 0; bx < c.blocksPerLine; bx++ {
				blockIndex := by*c.nBlocksX + bx
				coeffOffset := blockIndex * 64

				// Bounds check
				if coeffOffset+64 > len(c.coeffs) {
					break dcBlocks
				}

				// Decode DC coefficient
				if ah == 0 {
					// First pass - decode DC coefficient difference
					var diff int

					// Try to decode the DC coefficient
					diff = d.getVLC(d.dcHuff[c.dcTabSel], nil)

					// Always update predictor and store coefficient
					c.dcPred += diff
					v := int16(c.dcPred << al)
					c.coeffs[coeffOffset] = v
					if v != 0 {
						c.masks[blockIndex] |= 1
					} else {
						c.masks[blockIndex] &^= 1
					}
					blocksProcessed++
				} else {
					// Refinement pass - try to get a bit, getBit will return 0 if no data
					if d.getBit() > 0 {
						c.coeffs[coeffOffset] |= int16(1 << al)
						c.masks[blockIndex] |= 1
					}

					blocksProcessed++
				}

				// Handle restart markers
				if d.rstInterval > 0 && d.size > 0 {
					rstCount--
					if rstCount == 0 {
						if !d.processRestart(&nextRst, &rstCount, ah, 1, scanComp) {
							// Restart processing failed
						}
					}
				}
			}
		}

		d.alignAndRewind()
		return nil
	}

	// Interleaved scan path (multiple components)
	// Process ALL MCUs - critical for progressive mode
	for mby := 0; mby < d.mbHeight; mby++ {
		for mbx := 0; mbx < d.mbWidth; mbx++ {
			// Process all components for this MCU
			for i := 0; i < nCompScan; i++ {
				compIndex := scanComp[i]
				c := &d.comp[compIndex]

				for sby := 0; sby < c.ssY; sby++ {
					for sbx := 0; sbx < c.ssX; sbx++ {
						by := mby*c.ssY + sby
						bx := mbx*c.ssX + sbx

						if by >= c.nBlocksY || bx >= c.nBlocksX {
							continue
						}

						blockIndex := by*c.nBlocksX + bx
						coeffOffset := blockIndex * 64

						if coeffOffset+64 > len(c.coeffs) {
							continue
						}

						// Process the block
						if ah == 0 {
							// First pass - decode DC coefficient difference
							var diff int

							if d.bufBits == 0 && (d.markerHit || d.size == 0) {
								// No data left - use diff=0
								diff = 0
							} else {
								// Try to decode the DC coefficient
								diff = d.getVLC(d.dcHuff[c.dcTabSel], nil)
							}

							// Update predictor and store coefficient
							c.dcPred += diff
							v := int16(c.dcPred << al)
							c.coeffs[coeffOffset] = v
							if v != 0 {
								c.masks[blockIndex] |= 1
							} else {
								c.masks[blockIndex] &^= 1
							}
						} else {
							// Refinement pass
							if d.bufBits == 0 && (d.markerHit || d.size == 0) {
								// Skip refinement if no data
								continue
							}

							if d.getBit() > 0 {
								c.coeffs[coeffOffset] |= int16(1 << al)
								c.masks[blockIndex] |= 1
							}
						}
					}
				}
			}

			// Handle restart markers
			if d.rstInterval > 0 && d.size > 0 {
				rstCount--
				if rstCount == 0 {
					if !d.processRestart(&nextRst, &rstCount, ah, nCompScan, scanComp) {
						// Restart failed
					}
				}
			}
		}
	}

	d.alignAndRewind()

	return nil
}

// decodeScanBaseline decodes a baseline JPEG scan.
func (d *decoder) decodeScanBaseline(nCompScan int, scanComp [4]int) error {
	// Reset DC predictors at the start of the scan.
	for k := 0; k < d.ncomp; k++ {
		d.comp[k].dcPred = 0
	}

	// Reset EOB run for baseline.
	d.eobRun = 0

	for i := 0; i < nCompScan; i++ {
		d.scanned |= 1 << uint(scanComp[i])
	}

	// Calculate output block dimensions based on scaling
	outBlockW := 8 / d.scaleDenom
	outBlockH := 8 / d.scaleDenom

	// Without restart markers the grid is walked directly: the block offset
	// advances by one output block per column, so the per-MCU division, the
	// closure call, and the repeated component indexing all disappear. The
	// restart-interval path below keeps the indexed unit it resynchronizes on.
	if d.rstInterval == 0 {
		if nCompScan == 1 {
			c := &d.comp[scanComp[0]]
			rowStep := outBlockH * c.stride

			for by := 0; by < c.blocksPerCol; by++ {
				off := by * rowStep
				for bx := 0; bx < c.blocksPerLine; bx++ {
					d.decodeBlock(c, off)
					off += outBlockW
				}
			}

			d.alignAndRewind()

			return nil
		}

		var comps [4]*component
		for k := 0; k < nCompScan; k++ {
			comps[k] = &d.comp[scanComp[k]]
		}

		for mby := 0; mby < d.mbHeight; mby++ {
			for mbx := 0; mbx < d.mbWidth; mbx++ {
				for k := 0; k < nCompScan; k++ {
					c := comps[k]
					rowStep := outBlockH * c.stride

					for sby := 0; sby < c.ssY; sby++ {
						off := (mby*c.ssY+sby)*rowStep + mbx*c.ssX*outBlockW
						for sbx := 0; sbx < c.ssX; sbx++ {
							d.decodeBlock(c, off)
							off += outBlockW
						}
					}
				}
			}
		}

		d.alignAndRewind()

		return nil
	}

	// Restart intervals resynchronize on the MCU index, so they keep the
	// indexed unit; the plain grid above already returned for that case.
	var total int

	var decodeUnit func(i int)

	if nCompScan == 1 {
		// The component's own block raster, addressed through the padded stride.
		c := &d.comp[scanComp[0]]
		total = c.blocksPerLine * c.blocksPerCol

		decodeUnit = func(i int) {
			by, bx := i/c.blocksPerLine, i%c.blocksPerLine
			d.decodeBlock(c, by*outBlockH*c.stride+bx*outBlockW)
		}
	} else {
		total = d.mbWidth * d.mbHeight

		decodeUnit = func(i int) {
			mbx, mby := i%d.mbWidth, i/d.mbWidth

			for k := 0; k < nCompScan; k++ {
				c := &d.comp[scanComp[k]]

				for sby := 0; sby < c.ssY; sby++ {
					for sbx := 0; sbx < c.ssX; sbx++ {
						rowStart := (mby*c.ssY + sby) * outBlockH * c.stride
						colStart := (mbx*c.ssX + sbx) * outBlockW
						d.decodeBlock(c, rowStart+colStart)
					}
				}
			}
		}
	}

	d.decodeScanBaselineRestart(total, decodeUnit)

	// After all MCUs are decoded, we must finalize the bitstream synchronization.
	d.alignAndRewind()

	return nil
}

// decodeScanBaselineRestart decodes a baseline scan with restart intervals, resyncing on corruption.
func (d *decoder) decodeScanBaselineRestart(total int, decodeUnit func(i int)) {
	nextRst := 0

	for mcu := 0; mcu < total; {
		end := mcu + d.rstInterval
		if end > total {
			end = total
		}

		mcu = d.decodeBaselineInterval(mcu, end, decodeUnit)
		if mcu >= total {
			break
		}

		if !d.resyncToRestart(&nextRst) {
			break
		}
	}
}

// decodeBaselineInterval decodes MCUs [start, end), recovering from an entropy
// error by abandoning the rest of the interval. It returns the next MCU index.
func (d *decoder) decodeBaselineInterval(start, end int, decodeUnit func(i int)) (next int) {
	defer func() {
		if r := recover(); r != nil {
			if _, ok := r.(errDecode); ok {
				next = end

				return
			}

			panic(r)
		}
	}()

	for i := start; i < end; i++ {
		decodeUnit(i)
	}

	return end
}

// decodeScanProgressiveAC handles an AC scan in a progressive JPEG.
func (d *decoder) decodeScanProgressiveAC(nCompScan int, scanComp [4]int, ss, se, ah, al int) error {
	// AC scans must be non-interleaved (nCompScan=1).
	if nCompScan != 1 {
		return ErrInternal
	}

	rstCount := d.rstInterval
	nextRst := 0

	var decodeFunc func(*component, int, int, int, int, int, int)
	if ah == 0 {
		decodeFunc = d.decodeBlockACFirst
	} else {
		decodeFunc = d.decodeBlockACRefine
	}

	c := &d.comp[scanComp[0]]

	// Non-interleaved: iterate the true block raster, addressing with the nBlocksX stride.
	totalBlocks := c.blocksPerLine * c.blocksPerCol

	blockIndex := 0
	blocksExplicitlyProcessed := 0
	eobRunsApplied := 0

acBlocks:
	for by := 0; by < c.blocksPerCol; by++ {
		for bx := 0; bx < c.blocksPerLine; bx++ {
			maskIndex := by*c.nBlocksX + bx
			coeffOffset := maskIndex * 64

			// Bounds check for coefficient buffer
			if coeffOffset+64 > len(c.coeffs) || maskIndex >= len(c.masks) {
				break acBlocks
			}

			// Check if we have an active EOB run
			if d.eobRun > 0 {
				// Apply EOB run - this block gets EOB processing
				if ah > 0 {
					// Refinement continues past exhausted data; getBit returns 0.
					d.refineBlockEOB(c, coeffOffset, maskIndex, ss, se, al)
				}
				// For first pass (ah == 0), coefficients remain zero (already initialized)

				d.eobRun--
				eobRunsApplied++

				// Do NOT use 'continue' here. We must fall through to the restart marker check.
			} else {
				// No active EOB run - try to decode the block.
				remainingBlocks := totalBlocks - blockIndex

				decodeFunc(c, coeffOffset, ss, se, al, maskIndex, remainingBlocks)

				blocksExplicitlyProcessed++
			}

			blockIndex++

			// Handle restart markers (checked after every block)
			if d.rstInterval > 0 && d.size > 0 {
				rstCount--
				if rstCount == 0 {
					// AC scans are always single component (nCompScan=1).
					if !d.processRestart(&nextRst, &rstCount, ah, 1, scanComp) {
						// Termination requested (error or EOF).
						// processRestart already set d.markerHit=true.
					}
				}
			}
		}
	}

	// Clear any remaining EOB run for next scan
	if d.eobRun > 0 {
		d.eobRun = 0
	}

	d.alignAndRewind()

	return nil
}

// decodeBlockACFirst handles the first pass (Ah=0) AC coefficient decoding.
func (d *decoder) decodeBlockACFirst(c *component, offset, ss, se, al, blockIndex, remainingBlocks int) {
	// Check bounds before accessing coeffs
	if offset+64 > len(c.coeffs) {
		return
	}

	acHuff := d.acHuff[c.acTabSel]
	coefs := c.coeffs[offset : offset+64 : offset+64]

	for k := ss; k <= se; {
		// Ultra-fast path: 8-bit look-ahead, then the long-code path.
		var symbol int

		if d.bufBits >= 8 && !d.markerHit {
			value8 := (d.buf >> (d.bufBits - 8)) & 0xFF
			if entry := acHuff.lut[value8]; entry != 0 {
				d.bufBits -= int(entry & 0xFF)
				symbol = int(entry >> 8)
			} else {
				symbol = d.getHuffSymbol(acHuff)
			}
		} else {
			symbol = d.getHuffSymbol(acHuff)
		}

		s := symbol & 0x0F
		r := symbol >> 4

		if s == 0 {
			if r == 15 { // ZRL (Zero Run Length)
				k += 16
				continue
			}

			// EOB (End of Block) run
			run := 1 << r
			if r > 0 {
				run += d.getBits(int(r))
			}

			// Clamp EOB run to the number of remaining blocks. (JPEG standard Annex G.2.3)
			if run > remainingBlocks {
				run = remainingBlocks
			}

			// The run includes the current block, so store run-1.
			d.eobRun = run - 1

			return
		}

		k += r
		if k > se {
			return
		}

		// Read coefficient value
		val := d.getBits(s)

		if val < (1 << (s - 1)) {
			val += ((-1) << s) + 1
		}

		nat := zz[k]
		v := int16(val << al)
		coefs[nat] = v
		if v != 0 {
			c.masks[blockIndex] |= 1 << uint(k)
		}

		k++
	}
}

// decodeBlockACRefine handles the refinement pass (Ah>0) AC coefficient decoding.
func (d *decoder) decodeBlockACRefine(c *component, offset, ss, se, al, blockIndex, remainingBlocks int) {
	// Check bounds before accessing coeffs
	if offset+64 > len(c.coeffs) {
		return
	}

	acHuff := d.acHuff[c.acTabSel]
	delta := int32(1 << al)

	d.refineBlock(c, offset, &c.masks[blockIndex], acHuff, int32(ss), int32(se), delta, remainingBlocks)
}

// bandMask returns the block-mask word covering zigzag positions lo..hi.
func bandMask(lo, hi int) uint64 {
	return (^uint64(0) >> (63 - uint(hi))) & (^uint64(0) << uint(lo))
}

// refillReserve is how many bytes must remain before the refinement passes
// refill the bit buffer ahead of what they read. showBits treats a lone
// terminal 0xFF as data, which leaves d.size at 0 and hides the restart marker
// that byte introduces, and a refill that runs ahead changes where a truncated
// tail runs dry. Keeping the final bytes on the demand path keeps every cut of
// a restart marker decoding as it does without a refill.
const refillReserve = 64

// refineBlock implements progressive AC refinement working directly on the
// coefficient buffer and the block's non-zero mask.
//
// The bit buffer lives in locals across the block. Each symbol's run is
// resolved with mask arithmetic rather than one position at a time, and the
// correction bits for the non-zero coefficients it passes are read in one
// batch. Whenever too few bits are buffered the shared bitstream helpers take
// over, so markers, restart boundaries and truncated streams read exactly as
// they do bit by bit.
func (d *decoder) refineBlock(c *component, offset int, mask *uint64, t *huffTable, zigStart, zigEnd, delta int32, remainingBlocks int) {
	coefs := c.coeffs[offset : offset+64 : offset+64]
	band := bandMask(int(zigStart), int(zigEnd))
	m := *mask

	zig := zigStart
	buf, nb := d.buf, d.bufBits

	for zig <= zigEnd {
		// Refilling ahead of the symbol needs data to spare: see refillReserve.
		if nb < 32 && !d.markerHit && d.size > refillReserve {
			d.buf, d.bufBits = buf, nb
			d.showBits(32)
			buf, nb = d.buf, d.bufBits
		}

		var symbol int

		switch {
		case nb >= 16:
			if e := t.lut[(buf>>(nb-8))&0xFF]; e != 0 {
				nb -= int(e & 0xFF)
				symbol = int(e >> 8)
			} else if n, code, ok := t.decodeLong(uint32(buf>>(nb-16)) & 0xFFFF); ok {
				nb -= n
				symbol = int(code)
			}
		case nb >= 8 && d.size <= refillReserve && !d.markerHit:
			// The look-ahead a refill would take is not there; resolve the
			// code from the byte already buffered and let a miss fall back to
			// getHuffSymbol, which demands no more than a symbol needs.
			if e := t.lut[(buf>>(nb-8))&0xFF]; e != 0 {
				nb -= int(e & 0xFF)
				symbol = int(e >> 8)
			} else {
				d.buf, d.bufBits = buf, nb
				symbol = d.getHuffSymbol(t)
				buf, nb = d.buf, d.bufBits
			}
		default:
			d.buf, d.bufBits = buf, nb
			symbol = d.getHuffSymbol(t)
			buf, nb = d.buf, d.bufBits
		}

		run := symbol >> 4 // zero coefficients to skip
		var z int16

		switch symbol & 0x0f {
		case 0: // EOB or ZRL
			if run != 0x0f { // EOB
				eobRun := 1 << run
				if run > 0 {
					if nb >= run {
						nb -= run
						eobRun += int((buf >> nb) & (1<<run - 1))
					} else {
						d.buf, d.bufBits = buf, nb
						eobRun += d.getBits(run)
						buf, nb = d.buf, d.bufBits
					}
				}

				// Clamp EOB run (JPEG standard Annex G.2.3).
				d.eobRun = min(eobRun, remainingBlocks) - 1

				// Refine the non-zero coefficients left in this block before the
				// run takes effect for the blocks that follow.
				d.buf, d.bufBits = d.refineBits(coefs, m&band&(^uint64(0)<<uint(zig)), int16(delta), buf, nb)
				*mask = m

				return
			}
			// ZRL: skip 16 zero coefficients, refining existing ones in passing.
		case 1: // New non-zero coefficient
			z = int16(delta)

			var bit uint64
			if nb > 0 {
				nb--
				bit = (buf >> nb) & 1
			} else {
				d.buf, d.bufBits = buf, nb
				bit = uint64(d.getBit())
				buf, nb = d.buf, d.bufBits
			}

			if bit == 0 {
				z = -z
			}
		default:
			// Invalid symbol for a refinement scan; continue as best effort.
			continue
		}

		// The new coefficient lands on the (run+1)-th zero position from zig
		// on; every non-zero coefficient before it gets a correction bit.
		ahead := band & (^uint64(0) << uint(zig))
		free := ahead &^ m

		for i := run; i > 0 && free != 0; i-- {
			free &= free - 1
		}

		target := zigEnd + 1
		if free != 0 {
			target = int32(bits.TrailingZeros64(free))
		}

		buf, nb = d.refineBits(coefs, ahead&m&(1<<uint(target)-1), int16(delta), buf, nb)

		if target > zigEnd {
			break
		}

		if z != 0 {
			coefs[zz[target]] = z
			m |= 1 << uint(target)
		}

		zig = target + 1
	}

	d.buf, d.bufBits = buf, nb
	*mask = m
}

// refineBits reads one correction bit for each zigzag position in sel, in
// ascending order, and moves each corrected coefficient delta further from
// zero. buf and nb are the caller's bit buffer, returned updated. Past a
// marker or the end of data the bits read as zero, as getBit returns them.
func (d *decoder) refineBits(coefs []int16, sel uint64, delta int16, buf uint64, nb int) (uint64, int) {
	coefs = coefs[:64]

	// Refilling ahead of the correction bits needs data to spare: see
	// refillReserve. Without a refill each bit comes from getBit, exactly as
	// it does past the end of the data.
	if nb < bits.OnesCount64(sel) && !d.markerHit && d.size > refillReserve {
		d.buf, d.bufBits = buf, nb
		d.showBits(57)
		buf, nb = d.buf, d.bufBits
	}

	for sel != 0 {
		k := bits.TrailingZeros64(sel)
		sel &= sel - 1

		var bit int16
		if nb > 0 {
			nb--
			bit = int16((buf >> nb) & 1)
		} else {
			d.buf, d.bufBits = buf, nb
			bit = int16(d.getBit())
			buf, nb = d.buf, d.bufBits
		}

		u := zz[k&63]
		coefs[u] = refineCoef(coefs[u], delta, bit)
	}

	return buf, nb
}

// refineCoef applies one correction bit to a non-zero coefficient: when bit
// is 1 it moves v delta further from zero, keeping its sign. Branchless, as
// the bits are close to random.
func refineCoef(v, delta, bit int16) int16 {
	s := v >> 15

	return v + ((delta & -bit) ^ s - s)
}

// refineBlockEOB refines existing non-zero coefficients in a block during EOB run processing
func (d *decoder) refineBlockEOB(c *component, offset, blockIndex, ss, se, al int) {
	if offset+64 > len(c.coeffs) {
		return
	}

	coefs := c.coeffs[offset : offset+64 : offset+64]
	sel := c.masks[blockIndex] & bandMask(ss, se)

	d.buf, d.bufBits = d.refineBits(coefs, sel, int16(1<<al), d.buf, d.bufBits)
}

// postProcessProgressive performs dequantization and IDCT after all progressive scans are complete.
func (d *decoder) postProcessProgressive() error {
	// Calculate output block dimensions based on scaling
	outBlockW := 8 / d.scaleDenom
	outBlockH := 8 / d.scaleDenom

	for i := 0; i < d.ncomp; i++ {
		c := &d.comp[i]
		qt := d.qtab[c.qtSel]

		// Stride already computed in decodeSOF with scaled block width
		// c.stride = c.nBlocksX * outBlockW

		// Use c.nBlocksY * outBlockH as the padded height for scaled output
		paddedHeight := c.nBlocksY * outBlockH
		pixelSize := c.stride * paddedHeight

		if c.pixels == nil && pixelSize > 0 {
			c.pixels = make([]byte, pixelSize)
		}

		if len(c.coeffs) == 0 {
			continue
		}

		// Process all blocks using 2D iteration to avoid division
		blocksProcessed := 0

		for by := 0; by < c.nBlocksY; by++ {
			pixelY := by * outBlockH

			// Skip entire row if outside component height
			if pixelY >= c.height {
				continue
			}

			for bx := 0; bx < c.nBlocksX; bx++ {
				pixelX := bx * outBlockW

				// Skip blocks outside component width
				if pixelX >= c.width {
					continue
				}

				// Use simple linear coefficient indexing
				blockIndex := by*c.nBlocksX + bx
				coeffOffset := blockIndex * 64

				// Bounds check for coefficient buffer
				if coeffOffset+64 > len(c.coeffs) {
					continue
				}

				// Clear the work block and dequantize only the coefficients the
				// block's mask marks as non-zero (by zigzag index; bit 0 is DC).
				coefs := c.coeffs[coeffOffset : coeffOffset+64 : coeffOffset+64]
				d.block = [64]int32{}

				nz := uint64(1)
				if blockIndex < len(c.masks) {
					nz |= c.masks[blockIndex]
				}

				for nz != 0 {
					u := zz[bits.TrailingZeros64(nz)&63]
					nz &= nz - 1
					d.block[u] = dequant(int(coefs[u]), qt[u])
				}

				// Apply IDCT to pixel buffer
				if len(c.pixels) > 0 {
					outOffset := pixelY*c.stride + pixelX

					// Bounds check for pixel buffer
					if outOffset >= 0 && outOffset < len(c.pixels) &&
						pixelY < paddedHeight && pixelX < c.stride { // Use padded bounds for safety
						// Apply scaled IDCT
						idctScaled(&d.block, c.pixels, outOffset, c.stride, d.scaleDenom)
					}
				}

				blocksProcessed++
			}
		}

		// Free coefficients to save memory
		c.coeffs = nil
		c.masks = nil
	}

	return nil
}
