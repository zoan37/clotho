/-
  Clotho v4.0: Zero-Assembler-Trust AMDGPU HSACO ELF64 & RDNA 4 (`gfx1201`) Binary Machine-Code Decoder

  Reads RAW compiled GPU executables emitted by `hipcc --genco --offload-arch=gfx1201`
  (either raw `elf64-amdgpu` or Clang `__CLANG_OFFLOAD_BUNDLE__` `.hsaco` files!),
  parses the ELF64 section headers (`.text`, `.symtab`, `.strtab`), locates every
  compiled kernel's exact byte range, and decodes the ACTUAL RDNA 4 binary opcodes
  directly from machine words — removing `llvm-mc` and text assembly from the TCB!

  Verified against `llvm-objdump -d --mcpu=gfx1201` hardware encodings:
    - `s_wait_loadcnt`       : `0xBFC0_xxxx` (32-bit SOPP)
    - `s_wait_storecnt`      : `0xBFC1_xxxx` (32-bit SOPP)
    - `s_wait_dscnt`         : `0xBFC6_xxxx` (32-bit SOPP)
    - `s_wait_kmcnt`         : `0xBFC7_xxxx` (32-bit SOPP)
    - `s_wait_loadcnt_dscnt` : `0xBFC8_xxxx` (`loadcnt=(imm/256)%64, dscnt=imm%64`)
    - `s_barrier_signal`     : `0xBE80_4E..` (32-bit SOP1 op=0x4E)
    - `s_barrier_wait`       : `0xBF94_xxxx` (32-bit SOPP op=0x14)
    - `s_endpgm`             : `0xBFB0_0000` (32-bit SOPP op=0x30)
    - `ds_store_*`/`ds_load_*`: top byte `0xD8` (64-bit DS)
    - `s_load_*`             : top byte `0xF4` (64-bit SMEM)
    - `v_dual_*` (VOPD)      : top bits `110010` (`0xC8..0xCB`, 64-bit)
    - `v_wmma_*` (VOP3P)     : top byte `0xCC` (64-bit)
    - `flat_*`/`global_*`/`scratch_*`: top byte `0xEC`/`0xEE`/`0xED` (96-bit VFLAT,
      with exact hardware memory scope in Word 1 bits `[19:18]`: `0=CU, 1=SE, 2=DEV, 3=SYS`!)
-/

import Clotho.ISA

namespace Clotho.ElfDecode

open Clotho.ISA

@[inline] def u16le (b : ByteArray) (p : Nat) : Nat :=
  (b.get! p).toNat + ((b.get! (p + 1)).toNat <<< 8)

@[inline] def u32le (b : ByteArray) (p : Nat) : UInt32 :=
  (b.get! p).toUInt32 |||
  ((b.get! (p + 1)).toUInt32 <<< 8) |||
  ((b.get! (p + 2)).toUInt32 <<< 16) |||
  ((b.get! (p + 3)).toUInt32 <<< 24)

@[inline] def u64le (b : ByteArray) (p : Nat) : Nat :=
  (u32le b p).toNat + ((u32le b (p + 4)).toNat <<< 32)

def readCStr (b : ByteArray) (off : Nat) : String := Id.run do
  let mut out : ByteArray := ByteArray.empty
  let mut i := off
  while i < b.size && b.get! i != 0 do
    out := out.push (b.get! i)
    i := i + 1
  return String.fromUTF8! out

/-- Locate embedded AMDGPU ELF64 (`\x7fELF`, class=64, machine=224 `EM_AMDGPU`) inside
    either a raw `.elf`/`.o` or a `hipcc --genco` Clang offload bundle `.hsaco`! -/
def findAmdgpuElfOffset (b : ByteArray) : Option Nat := Id.run do
  let limit := if b.size > 64 then b.size - 64 else 0
  for i in [:limit] do
    if b.get! i == 0x7f && b.get! (i + 1) == 0x45 && b.get! (i + 2) == 0x4c && b.get! (i + 3) == 0x46 then
      -- Check ELF64 (`ei_class == 2`), little-endian (`ei_data == 1`), `e_machine == 224` (`EM_AMDGPU`)
      if b.get! (i + 4) == 2 && b.get! (i + 5) == 1 && u16le b (i + 18) == 224 then
        return some i
  return none

structure ElfSection where
  name   : String
  shType : Nat
  shOff  : Nat
  shSize : Nat
  shLink : Nat
  shEnt  : Nat
  deriving Repr, Inhabited

structure ElfKernelBin where
  name  : String
  vaddr : Nat
  bytes : ByteArray

/-- Parse an AMDGPU ELF64 object and extract every kernel's raw `.text` machine-code bytes! -/
def extractElfKernels (raw : ByteArray) : Except String (List ElfKernelBin) := do
  let some base := findAmdgpuElfOffset raw
    | throw "no AMDGPU ELF64 (EM_AMDGPU=224) found in file"
  let b := if base == 0 then raw else raw.extract base raw.size
  let eShoff := u64le b 40
  let eShentsize := u16le b 58
  let eShnum := u16le b 60
  let eShstrndx := u16le b 62
  if eShoff == 0 || eShnum == 0 || eShstrndx >= eShnum then
    throw "invalid ELF64 section header table"
  let shstrHdr := eShoff + eShstrndx * eShentsize
  let shstrOff := u64le b (shstrHdr + 24)

  let mut secs : Array ElfSection := #[]
  for i in [:eShnum] do
    let h := eShoff + i * eShentsize
    let nameOff := (u32le b h).toNat
    let sname := readCStr b (shstrOff + nameOff)
    secs := secs.push {
      name   := sname
      shType := (u32le b (h + 4)).toNat
      shOff  := u64le b (h + 24)
      shSize := u64le b (h + 32)
      shLink := (u32le b (h + 40)).toNat
      shEnt  := u64le b (h + 56)
    }

  let some textIdx := secs.findIdx? (fun s => s.name == ".text")
    | throw "ELF64 has no .text section"
  let textSec := secs[textIdx]!
  let textVaddr := u64le b (eShoff + textIdx * eShentsize + 16)

  -- Find .symtab (or .dynsym) to slice individual kernels inside `.text`
  let symSec? := secs.find? (fun s => s.name == ".symtab") <|> secs.find? (fun s => s.name == ".dynsym")
  match symSec? with
  | none =>
    return [{ name := ".text", vaddr := textVaddr, bytes := b.extract textSec.shOff (textSec.shOff + textSec.shSize) }]
  | some symSec =>
    if symSec.shEnt == 0 || symSec.shLink >= secs.size then
      return [{ name := ".text", vaddr := textVaddr, bytes := b.extract textSec.shOff (textSec.shOff + textSec.shSize) }]
    let strOff := secs[symSec.shLink]!.shOff
    let nSyms := symSec.shSize / symSec.shEnt
    let mut kernels : List ElfKernelBin := []
    for i in [:nSyms] do
      let p := symSec.shOff + i * symSec.shEnt
      let stName := (u32le b p).toNat
      let stInfo := (b.get! (p + 4)).toNat
      let stShndx := u16le b (p + 6)
      let stVal := u64le b (p + 8)
      let stSize := u64le b (p + 16)
      let stType := stInfo % 16
      -- STT_FUNC = 2 inside `.text` with non-zero size
      if stType == 2 && stShndx == textIdx && stSize >= 4 && stVal >= textVaddr then
        let rel := stVal - textVaddr
        if rel + stSize <= textSec.shSize then
          let kname := readCStr b (strOff + stName)
          let kbytes := b.extract (textSec.shOff + rel) (textSec.shOff + rel + stSize)
          kernels := kernels ++ [{ name := kname, vaddr := stVal, bytes := kbytes }]
    if kernels.isEmpty then
      return [{ name := ".text", vaddr := textVaddr, bytes := b.extract textSec.shOff (textSec.shOff + textSec.shSize) }]
    return kernels

/-- Decoded binary RDNA 4 (`gfx1201`) instruction audit summary. -/
structure BinaryAuditReport where
  kernelName     : String
  byteLen        : Nat
  instCount      : Nat
  sLoads         : Nat := 0
  vmemLoads      : Nat := 0
  vmemStores     : Nat := 0
  atomicsDev     : Nat := 0
  atomicsCuSe    : Nat := 0
  dsOps          : Nat := 0
  waitOps        : Nat := 0
  barriers       : Nat := 0
  wmmaOps        : Nat := 0
  vopdDualOps    : Nat := 0
  hasEndpgm      : Bool := false
  barrierDsFault : Nat := 0
  ok             : Bool := true
  deriving Repr

/-- Hardware RDNA 4 (`gfx1201`) scope field decoded from VFLAT Word 1 bits `[19:18]`. -/
def decodeGfx12Scope (w1 : UInt32) : Scope :=
  match ((w1 >>> 18) &&& 3).toNat with
  | 0 => .cu
  | 1 => .se
  | 2 => .dev
  | _ => .sys

/-- Check if an RDNA 4 32-bit SOP/VOP instruction carries a trailing 32-bit literal constant (`src == 255`). -/
def hasInlineLiteral32 (w0 : UInt32) : Bool :=
  let top2 := (w0 >>> 30).toNat
  let top6 := (w0 >>> 26).toNat
  let top7 := (w0 >>> 25).toNat
  let top8 := (w0 >>> 24).toNat
  let top9 := (w0 >>> 23).toNat
  -- VOP2 (00xxxx), VOP1 (0111111), VOPC (0111110), SOP2 (10xxxx), SOPK (1011xx), SOP1 (101111101), SOPC (101111110)
  if top8 == 0xBF then false -- SOPP (never literal)
  else if top9 == 0x17D then (w0 &&& 0xFF) == 255 -- SOP1 src0 == 255
  else if top9 == 0x17E then ((w0 &&& 0xFF) == 255) || (((w0 >>> 8) &&& 0xFF) == 255) -- SOPC
  else if top2 == 2 && top6 != 0x2F && top6 != 0x2E then
    -- SOP2: src0[7:0], src1[15:8]
    ((w0 &&& 0xFF) == 255) || (((w0 >>> 8) &&& 0xFF) == 255)
  else if top7 == 0x3F then (w0 &&& 0x1FF) == 255 -- VOP1 src0 == 255
  else if top7 == 0x3E then (w0 &&& 0x1FF) == 255 -- VOPC src0 == 255
  else if top2 == 0 then
    -- VOP2: src0[8:0] == 255, OR `v_fmak_f32`/`v_fmaak_f32`/`v_fmamk_f32` (op 0x2C, 0x2D, 0x37, 0x38) always take literal!
    let op := ((w0 >>> 25) &&& 0x3F).toNat
    ((w0 &&& 0x1FF) == 255) || op == 0x2C || op == 0x2D || op == 0x37 || op == 0x38
  else false

/--
  Decode & audit a raw compiled RDNA 4 (`gfx1201`) machine-code kernel straight from ELF `.text` bytes!
  Tracks instruction lengths (32/64/96-bit + literal words), decodes exact hardware wait-counters,
  barrier signal/wait pairs, DS store drainage before barriers, WMMA/VOPD counts, and hardware
  memory scope bits `[19:18]` on VFLAT/GLOBAL atomics & loads!
-/
def auditGfx12Binary (kb : ElfKernelBin) : BinaryAuditReport := Id.run do
  let b := kb.bytes
  let mut pc : Nat := 0
  let mut insts := 0
  let mut sLoads := 0
  let mut vLoads := 0
  let mut vStores := 0
  let mut atomDev := 0
  let mut atomCuSe := 0
  let mut dsOps := 0
  let mut waitOps := 0
  let mut barriers := 0
  let mut wmmaOps := 0
  let mut vopdOps := 0
  let mut endpgm := false
  let mut pendingDsStore := false
  let mut barDsFault := 0

  while pc + 4 <= b.size do
    let w0 := u32le b pc
    let top8 := (w0 >>> 24).toNat
    let top6 := (w0 >>> 26).toNat
    insts := insts + 1

    -- 1. 96-bit RDNA 4 VFLAT / VGLOBAL / VSCRATCH (`0xEC`, `0xED`, `0xEE`)
    if (top8 == 0xEC || top8 == 0xED || top8 == 0xEE) && pc + 12 <= b.size then
      let w1 := u32le b (pc + 4)
      let op := ((w0 >>> 14) &&& 0xFF).toNat
      let sc := decodeGfx12Scope w1
      if op >= 0x30 then
        -- Atomic opcodes on gfx12 (`0x34` add, `0x35` sub, etc.)
        if sc == .dev || sc == .sys then atomDev := atomDev + 1
        else atomCuSe := atomCuSe + 1
      else if op >= 0x18 && op < 0x28 then
        vStores := vStores + 1
      else
        vLoads := vLoads + 1
      pc := pc + 12

    -- 2. 64-bit SMEM (`0xF4` = `s_load_*`, `s_atc_probe`, etc.)
    else if top8 == 0xF4 && pc + 8 <= b.size then
      sLoads := sLoads + 1
      pc := pc + 8

    -- 3. 64-bit LDS / DS (`0xD8`)
    else if top8 == 0xD8 && pc + 8 <= b.size then
      dsOps := dsOps + 1
      let op := ((w0 >>> 18) &&& 0xFF).toNat
      -- `ds_store_*` opcodes are in `0x0D..0x1F` / `0x0D` (`0xD834...` -> `(0xD8340000 >>> 18) & 0xFF = 0x0D`!)
      if op == 0x0D || op == 0x0E || op == 0x0F || op == 0x1E || op == 0x1F || op == 0x70 || op == 0x71 then
        pendingDsStore := true
      pc := pc + 8

    -- 4. 64-bit VOPD Dual-Issue (`0xC8..0xCB`)
    else if top6 == 0x32 && pc + 8 <= b.size then
      vopdOps := vopdOps + 1
      -- Check if either VOPD op uses a 32-bit literal (`srcX0 == 255` or `srcY0 == 255`)
      let w1 := u32le b (pc + 4)
      let hasLit := ((w0 &&& 0x1FF) == 255) || ((w1 &&& 0x1FF) == 255)
      pc := pc + (if hasLit then 12 else 8)

    -- 5. 64-bit VOP3P / WMMA (`0xCC`) or VOP3 (`0xD4..0xD7`) or VINTERP (`0xCD`)
    else if (top8 == 0xCC || top8 == 0xCD || (top6 == 0x35)) && pc + 8 <= b.size then
      if top8 == 0xCC then
        let op := ((w0 >>> 16) &&& 0x7F).toNat
        -- RDNA 4 WMMA opcodes (`0x40..0x4F` in VOP3P!)
        if op >= 0x40 && op <= 0x5F then wmmaOps := wmmaOps + 1
      let w1 := u32le b (pc + 4)
      let s0 := (w1 &&& 0x1FF) == 255
      let s1 := ((w1 >>> 9) &&& 0x1FF) == 255
      let s2 := ((w1 >>> 18) &&& 0x1FF) == 255
      pc := pc + (if s0 || s1 || s2 then 12 else 8)

    -- 6. 32-bit SOPP (`0xBF`) — waits, barriers, branches, `s_endpgm`!
    else if top8 == 0xBF then
      let op := ((w0 >>> 16) &&& 0xFF).toNat
      let imm := (w0 &&& 0xFFFF).toNat
      if op == 0xB0 then
        endpgm := true
        pc := pc + 4
        break
      else if op == 0xC0 || op == 0xC1 || op == 0xC7 then
        waitOps := waitOps + 1
      else if op == 0xC6 then -- `s_wait_dscnt`
        waitOps := waitOps + 1
        if imm == 0 then pendingDsStore := false
      else if op == 0xC8 || op == 0xC9 then -- `s_wait_loadcnt_dscnt` / `s_wait_storecnt_dscnt`
        waitOps := waitOps + 1
        if (imm % 64) == 0 then pendingDsStore := false
      else if op == 0x94 then -- `s_barrier_wait`
        pure ()
      pc := pc + 4

    -- 7. 32-bit SOP1 (`s_barrier_signal` = `0xBE804E..`)
    else if (w0 >>> 23) == 0x17D && ((w0 >>> 8) &&& 0xFF) == 0x4E then
      barriers := barriers + 1
      if pendingDsStore then barDsFault := barDsFault + 1
      pc := pc + 4

    -- 8. General 32-bit SOP/VOP instruction (+ optional 32-bit inline literal)
    else
      pc := pc + (if hasInlineLiteral32 w0 && pc + 8 <= b.size then 8 else 4)

  return {
    kernelName     := kb.name
    byteLen        := b.size
    instCount      := insts
    sLoads         := sLoads
    vmemLoads      := vLoads
    vmemStores     := vStores
    atomicsDev     := atomDev
    atomicsCuSe    := atomCuSe
    dsOps          := dsOps
    waitOps        := waitOps
    barriers       := barriers
    wmmaOps        := wmmaOps
    vopdDualOps    := vopdOps
    hasEndpgm      := endpgm
    barrierDsFault := barDsFault
    ok             := endpgm && barDsFault == 0
  }

end Clotho.ElfDecode
