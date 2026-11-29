# Heimdall: compute flag and RAM yield

Heimdall is a voice assistant for the Mac whose speaking voice (Drama 3) needs the whole GPU while it generates. Two
small file contracts let Arsenal and Heimdall share one Mac: Arsenal pauses its generation while Heimdall speaks
(the red/green flag), and Heimdall unloads its voice when Arsenal must load a model that would not otherwise fit (the
RAM yield). This is Arsenal's half of the contract. Code: `Sources/ArsenalCore/Runtime/ComputeFlag.swift`, `Sources/ArsenalCore/Service/HeimdallYield.swift`.

## Where

Heimdall's data folder: one of `Heimdall T3`, `Heimdall` and `Heimdall Alpha` in `~/Library/Application Support`
(the editions), or the folder `ARSENAL_HEIMDALL_DIR` names (lab runs). Arsenal follows the edition folder whose
`compute/flag.json` was written last, else the first that exists (`HeimdallLink.data`, chosen at each look at the flag; a memory ask keeps its folder until it is released). Arsenal
1.0.4 and earlier read only `Heimdall` while Heimdall T3 writes in `Heimdall T3`, so they never paused for its speech;
Heimdall T3 now links `Heimdall/compute` and
`Heimdall/memory-needs` to its own folders when no other `Heimdall` folder exists, which covers those versions too.
Only the installed app (an `.app` bundle on the default support folder) or a process given `ARSENAL_HEIMDALL_DIR`
takes part (`HeimdallLink.forProcess`); tests, tools and lab runs on an isolated `ARSENAL_SUPPORT_DIR` never read or
write Heimdall's files. Every write is a whole file renamed into place. Times are unix seconds; unknown fields are
ignored; another `version` counts as absent.

| File | Writer | Content |
| --- | --- | --- |
| `compute/flag.json` | Heimdall | `{"version":1,"state":"red"\|"green","seq":N,"holder":"heimdall","pid":P,"reason":"Jarvis speech","since":T,"started":T,"expires":T}` |
| `compute/arsenal.json` | Arsenal | `{"version":1,"state":"paused"\|"running","seq":N,"workers":K,"pid":P,"at":T}` |
| `memory-needs/arsenal-<model>.json` | Arsenal | `{"bytes":B,"why":"Arsenal <name>","yield":true,"until":T,"pid":P,"pid_start":S}` |
| `compute/yield.json` | Heimdall | `{"version":1,"state":"none"\|"yielding"\|"yielded","asked_by":[…],"released":[…],"keeps":[…],"pid":P,"at":T}` |

## The red/green flag

- While Heimdall generates speech, Arsenal yields until the whole reply is synthesized, not one
  sentence. Heimdall writes red before the first part of a reply generates and holds it while any part of the reply
  is queued, synthesizing or playing, across all its `speak` calls; green follows 750 ms after the reply ends. While
  red it rewrites the file every 2 s with `expires` 10 s ahead, so a Heimdall that dies leaves a red that lapses by
  itself.
- The cap renews while sentences still come: at each refresh Heimdall moves `since` to the present as long as it made
  audio in the last 60 s, so a reply of any length is covered to its last sentence (`started` keeps when red went up;
  Arsenal ignores it). With no audio for 60 s Heimdall writes green itself; the next audio raises a new red.
- Red counts only if the file is version 1, says red, now is before `expires`, now − `since` ≤ 180 s, and the writer's
  pid is alive (`ComputeFlag.isRed`; Heimdall's `compute_flag::is_red` checks the same fixtures). Anything else, an
  absent or unreadable file included, is green.
- `ComputeFlag` reads the file every 50 ms while any worker has a job running, and not at all otherwise. On red every
  worker with a job running is stopped (SIGSTOP to its process group); on green it continues (SIGCONT) from where it
  stopped. This covers every model and engine with no code inside them: the CPU stops at once, and the GPU finishes
  only the command buffers already committed (at most the step or chunk in flight). Nothing is cancelled and no
  memory is freed. The pause bound is the 50 ms poll plus that committed work.
- While paused, a job's deadlines wait; on green each starts again. Cancel, unload and quit continue the worker first
  so it can stop. Idle workers take no part, and a control request (ping, status) to an idle worker is answered at once; one sent
  to a worker whose job is paused waits for green (Heimdall renews the red while its reply still makes audio), its deadline paused with the job.
  The 180 s cap counts from the red's `since`, which Heimdall renews while its reply still makes audio. Every
  runner is covered by the stop, whatever it runs: FLUX 3's diffusion steps, LLM token batches, audio chunks. The
  signal lands between their steps without a check inside them. Arsenal answers each change in
  `compute/arsenal.json` (only when Heimdall's `compute` folder exists).

## RAM yield

- When a Load does not fit under Arsenal's memory line (`checkLoadMemory`) and the request does not say force,
  Arsenal writes `memory-needs/arsenal-<model>.json` with `"yield": true` (`askHeimdallForRoom`).
  Only a Load asks; admission queries (the menu, the API's pre-check) never write it, and while Heimdall runs (its
  `flag.json` exists) they let such a Load go ahead to ask instead of refusing it.
- Heimdall unloads its voice (Drama 3) and its search indexer, never its listening models (voice activity, turn
  detection, transcription, the decider), and writes `yield.json`: `yielding`, then `yielded` once both are out.
- Arsenal re-checks every 250 ms and loads as soon as the model fits. It stops waiting after 45 s, after 5 s with no
  answer from Heimdall (not running), or 10 s after `yielded` without enough room; then it deletes the file and the
  Load is refused exactly as before (Cancel or Load Anyway).
- The ask is a lease. `until` is 60 s ahead and Arsenal rewrites the file every 20 s while the
  Load waits or loads and while a run of the model runs (`HeimdallYield.renewal`). A model that only sits loaded (a
  manual Load, a run that ended) asks no more: the file is deleted at the next renewal, as when the Load fails or the
  model unloads. The loaded model is then memory in use like any other, and Heimdall's normal line decides when its
  voice has room again.
- Heimdall counts an ask at most 90 s after its last write, and only while its writer lives: `pid` answers and its
  start time (`pid_start`, unix seconds, the kernel's `p_starttime`) matches within 1 s. A crashed or force-quit
  Arsenal's ask ends at Heimdall's next reading. At launch Arsenal also deletes leftovers whose writer is gone
  (`releaseAll`). Heimdall reloads what it let go once memory is back.
- A worker paused for red when Arsenal crashes is not left stopped: it runs in its own process group, which the
  crash orphans, and the kernel sends a stopped orphaned group SIGHUP and SIGCONT, which ends the worker
  (`Tests/ArsenalCoreTests/Runtime/StrandedWorkerTests.swift`).

## Checks

`scripts/test.sh --filter 'ComputeFlag|HeimdallYield|aJobPauses|aStaleRed|aRedFromHeimdallT3|cancelAndUnloadDuringRed|controlRequestsAndIdle|theAsk|renewing|aWriter|aWorker'`:
the reader rule, the edition folders (a red in `Heimdall T3` pauses jobs; the folder written last wins), a stub worker generating in steps that pauses on red and goes on whole on green (its 0.3 s stall
deadline never fires during a 1 s red), a stale or dead-writer red, cancel and unload during red, and the yield's
need file and wait, the ask's lease and its writer check, and a worker stranded by a crash (fakes: /bin/sh as Arsenal, /bin/sleep as the worker).
