/-
  Clotho v2.5: Plain-Text `.litmus` Concurrency File Parser & Certified Runner

  Parses standalone `.litmus` files (inspired by Lachesis's `litmus/*.litmus` format)
  into `Clotho.Search.LitmusSpec`, runs exhaustive `(rf, co)` search backed by
  `searchLitmus_forbidden_sound` / `searchLitmus_faulty_sound` / `searchLitmus_safe_sound`,
  and checks verdicts against the declared `expect` line (`forbidden`, `allowed`, `bad`).

  Example `.litmus` file:
    name MP_ScopeDev_CrossWG
    expect forbidden
    locs data flag
    thread 1 cu=0 se=0
      write global data 42 plain dev
      write global flag 1 release dev
    thread 2 cu=1 se=1
      read global flag 1 acquire dev
      read global data 0 plain dev
-/

import Clotho.MemModel
import Clotho.Search

namespace Clotho.LitmusParser

open Clotho.ISA
open Clotho.MemModel
open Clotho.Search

inductive ExpectKind where
  | forbidden   -- Target weak outcome must have 0 admitted executions
  | allowed     -- Target outcome admitted AND all admitted executions fault-free
  | bad         -- Target outcome admitted with a DataRace or WaitCntHazard
  deriving DecidableEq, Repr, BEq

structure ParsedLitmus where
  name   : String
  expect : ExpectKind
  spec   : LitmusSpec
  deriving Repr

def parseScopeWord (s : String) : Except String Scope :=
  match s.toLower with
  | "wave" => .ok .wave
  | "cu" | "wg" | "workgroup" => .ok .cu
  | "se" => .ok .se
  | "dev" | "agent" | "gpu" => .ok .dev
  | "sys" | "system" => .ok .sys
  | _ => .error s!"unknown scope: {s}"

def parseOrderWord (s : String) : Except String MemOrder :=
  match s.toLower with
  | "plain" | "na" => .ok .plain
  | "relaxed" | "rlx" => .ok .relaxed
  | "acquire" | "acq" => .ok .acquire
  | "release" | "rel" => .ok .release
  | "acqrel" | "acq_rel" => .ok .acqRel
  | _ => .error s!"unknown order: {s}"

def parseSpaceWord (s : String) : Except String MemSpace :=
  match s.toLower with
  | "global" | "vmem" => .ok .global
  | "lds" | "shared" => .ok .lds
  | _ => .error s!"unknown space: {s}"

def lookupLoc (locs : List (String × Nat × MemSpace)) (name : String) : Except String (Nat × MemSpace) :=
  match locs.find? (fun p => p.1 == name) with
  | some (_, addr, sp) => .ok (addr, sp)
  | none => .error s!"undeclared location: {name}"

def parseKeyNat (toks : List String) (key : String) (dflt : Nat) : Nat :=
  toks.foldl (fun acc t =>
    if t.startsWith (key ++ "=") then
      match (t.drop (key.length + 1)).toNat? with
      | some v => v
      | none => acc
    else acc) dflt

/-- Parse a standalone `.litmus` text file into a `ParsedLitmus` specification. -/
def parseLitmus (text : String) : Except String ParsedLitmus := do
  let lines := text.splitOn "\n"
  let mut name := "unnamed"
  let mut expect : ExpectKind := .forbidden
  let mut locs : List (String × Nat × MemSpace) := []
  let mut events : Array Event := #[]
  let mut wantReads : List (Nat × UInt32) := []
  let mut curTid : Nat := 1
  let mut curPo : Nat := 0
  let mut curHw : HwLoc := {}
  let mut inited : Bool := false

  let emitInits (ls : List (String × Nat × MemSpace)) (evs : Array Event) : Array Event :=
    ls.foldl (fun arr (_, addr, sp) =>
      arr.push {
        id := arr.size, tid := 0, poIdx := arr.size,
        hw := {}, space := sp, addr := addr,
        order := .plain, scope := .dev, kind := .init
      }) evs

  for raw in lines do
    let line := match raw.splitOn "#" with | [] => "" | h :: _ => h.trim
    if line.isEmpty then continue
    let toks := (line.splitOn " ").filter (fun s => !s.isEmpty)
    match toks with
    | [] => continue
    | "name" :: rest =>
      name := String.intercalate " " rest
    | "expect" :: [ek] =>
      expect ← match ek.toLower with
        | "forbidden" => .ok .forbidden
        | "allowed" | "safe" => .ok .allowed
        | "bad" | "fault" | "race" => .ok .bad
        | _ => .error s!"unknown expect: {ek}"
    | "arch" :: _ => continue
    | "locs" :: names =>
      for nm in names do
        let (sp, clean) :=
          if nm.startsWith "lds:" then (.lds, nm.drop 4)
          else (.global, nm)
        locs := locs ++ [(clean, locs.length, sp)]
    | "thread" :: tidStr :: rest =>
      if !inited then
        events := emitInits locs events
        inited := true
      curTid ← match tidStr.toNat? with | some v => .ok v | none => .error s!"bad tid: {tidStr}"
      curPo := 0
      curHw := {
        dev  := parseKeyNat rest "dev" 0
        se   := parseKeyNat rest "se" 0
        cu   := parseKeyNat rest "cu" 0
        wave := parseKeyNat rest "wave" 0
        lane := parseKeyNat rest "lane" 0
      }
    | op :: args =>
      if !inited then
        events := emitInits locs events
        inited := true
      let waitDrained := !(args.contains "nowait")
      let cleanArgs := args.filter (fun a => a != "nowait")
      let evId := events.size
      match op.toLower, cleanArgs with
      | "write", [spS, locS, valS, ordS, scS] =>
        let sp ← parseSpaceWord spS
        let (addr, _) ← lookupLoc locs locS
        let val ← match valS.toNat? with | some v => .ok (UInt32.ofNat v) | none => .error s!"bad val: {valS}"
        let ord ← parseOrderWord ordS
        let sc ← parseScopeWord scS
        events := events.push { id := evId, tid := curTid, poIdx := curPo, hw := curHw,
                                space := sp, addr := addr, order := ord, scope := sc,
                                kind := .write val, waitDrained := waitDrained }
        curPo := curPo + 1
      | "read", [spS, locS, wantS, ordS, scS] =>
        let sp ← parseSpaceWord spS
        let (addr, _) ← lookupLoc locs locS
        let ord ← parseOrderWord ordS
        let sc ← parseScopeWord scS
        let wantVal ← match wantS.toNat? with | some v => .ok (UInt32.ofNat v) | none => .error s!"bad want: {wantS}"
        events := events.push { id := evId, tid := curTid, poIdx := curPo, hw := curHw,
                                space := sp, addr := addr, order := ord, scope := sc,
                                kind := .read wantVal, waitDrained := waitDrained }
        wantReads := wantReads ++ [(evId, wantVal)]
        curPo := curPo + 1
      | "rmw", [spS, locS, oldS, newS, ordS, scS] =>
        let sp ← parseSpaceWord spS
        let (addr, _) ← lookupLoc locs locS
        let oldV ← match oldS.toNat? with | some v => .ok (UInt32.ofNat v) | none => .error s!"bad old: {oldS}"
        let newV ← match newS.toNat? with | some v => .ok (UInt32.ofNat v) | none => .error s!"bad new: {newS}"
        let ord ← parseOrderWord ordS
        let sc ← parseScopeWord scS
        events := events.push { id := evId, tid := curTid, poIdx := curPo, hw := curHw,
                                space := sp, addr := addr, order := ord, scope := sc,
                                kind := .rmw oldV newV, waitDrained := waitDrained }
        wantReads := wantReads ++ [(evId, oldV)]
        curPo := curPo + 1
      | "fence", [ordS, scS] =>
        let ord ← parseOrderWord ordS
        let sc ← parseScopeWord scS
        events := events.push { id := evId, tid := curTid, poIdx := curPo, hw := curHw,
                                space := .global, addr := 0, order := ord, scope := sc,
                                kind := .fence, waitDrained := waitDrained }
        curPo := curPo + 1
      | "barrier_signal", [bidS] =>
        let bid := (bidS.toInt?).getD (-1)
        events := events.push { id := evId, tid := curTid, poIdx := curPo, hw := curHw,
                                space := .lds, addr := 0, order := .release, scope := .cu,
                                kind := .barrierSignal bid, waitDrained := waitDrained }
        curPo := curPo + 1
      | "barrier_wait", [bidS] =>
        let bid := (bidS.toInt?).getD (-1)
        events := events.push { id := evId, tid := curTid, poIdx := curPo, hw := curHw,
                                space := .lds, addr := 0, order := .acquire, scope := .cu,
                                kind := .barrierWait bid, waitDrained := waitDrained }
        curPo := curPo + 1
      | _, _ => throw s!"unsupported litmus line: {line}"

  return {
    name := name
    expect := expect
    spec := { name := name, events := events, wantReads := wantReads }
  }

/-- Evaluate a parsed `.litmus` file against its expected verdict. -/
def judgeLitmus (p : ParsedLitmus) : Bool × String :=
  match searchLitmus p.spec with
  | .forbidden n =>
    let ok := p.expect == .forbidden
    (ok, s!"FORBIDDEN (searched {n} execs, 0 admitted)")
  | .allowedSafe _ n =>
    let ok := p.expect == .allowed
    (ok, s!"ALLOWED+SAFE (searched {n} execs, certified)")
  | .allowedFaulty _ r wh n =>
    let ok := p.expect == .bad
    (ok, s!"BAD (searched {n} execs, dataRace={r}, waitCntHaz={wh})")

end Clotho.LitmusParser
