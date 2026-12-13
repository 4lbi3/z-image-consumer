"""Negative controls for the CPU tests: each test must fail when the regression it guards
comes back.

The tree is copied to a temporary directory (the weights linked, not copied). In the copy,
one regression at a time is put back (the code before the fix, or its essence), the test
modules that guard it run and must fail; then the file is restored. At the end the whole
suite must pass again in the copy. Exit status 1 when a regression goes unnoticed.

usage: python tools/negative_controls.py [--no-weights] [--only NAME[,NAME...] ...]

--no-weights: as from a fresh clone, without the weights and the calibrated profiles; the
tests that need them are skipped, and every regression must still be caught.

--only NAME ...: only the regressions whose names start with one of these, given apart or
with commas (``--only UI`` or ``--only PG,R3-1``); the whole suite still runs at the end.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

MUTATIONS = [
    # P1-1: what the downloader and the oracle may delete
    ("P1-1 staging overlap", "tools/fetch_weights.py",
     "    if inside(staging, output) or inside(output, staging):",
     "    if False:", "tests.test_fetch_weights"),
    ("P1-1 staging removed without marker", "tools/fetch_weights.py",
     "    if staging.name == STAGING_NAME and (staging / STAGING_MARKER).exists():",
     "    if staging.exists():", "tests.test_fetch_weights"),
    ("P1-1 oracle overlap", "tools/oracle.py",
     "    if inside(directory, snapshot) or inside(snapshot, directory):",
     "    if False:", "tests.test_oracle"),
    # P1-2: truncated shards, resume
    ("P1-2 header vs file size", "zimage_consumer/weights.py",
     "    if base + position != size:", "    if False:", "tests.test_weights"),
    ("P1-2 short read accepted", "zimage_consumer/streaming.py",
     "                    if done >= needed:", "                    if True:", "tests.test_weights"),
    ("P1-2 resume trusts done", "tools/fetch_weights.py",
     '    if not record.get("done") or not path.is_file():\n        return False',
     '    if record.get("done"):\n        return True', "tests.test_fetch_weights"),
    # P1-3: one VRAM cap
    ("P1-3 runtime cap from the measured outside", "zimage_consumer/runtime.py",
     "self.allocator_cap = budget.allocator_cap(vram_budget_gib, self.context_bytes) - margin_change",
     "self.allocator_cap = budget.allocator_cap(vram_budget_gib, self.outside_bytes) - margin_change",
     "tests.test_vram_contract"),
    ("P1-3 Windows: other programs unseen", "zimage_consumer/engine.py",
     "        others = view.others_bytes() if view is not None else None",
     "        others = None", "tests.test_vram_contract"),
    ("P1-3 budget above the device", "zimage_consumer/runtime.py",
     "        if vram_budget_gib * 2**30 > self.device_total:", "        if False:", "tests.test_vram_contract"),
    # P1-4: recovery
    ("P1-4 close leaves the loader", "zimage_consumer/runtime.py",
     "        self.stop_loaders()\n        try:\n            if self.dit is not None:",
     "        try:\n            if self.dit is not None:", "tests.test_recovery"),
    ("P1-4 worker dies on a save error", "zimage_consumer/server.py",
     "            except BaseException as error:  # the worker outlives any job",
     "            except ZeroDivisionError as error:", "tests.test_recovery"),
    ("P1-4 save outside the job's recovery", "zimage_consumer/server.py",
     ["            path = result.save(self.out)\n        except budget.Infeasible",
      '        job.status = "done"\n        job.result = {'],
     ["        except budget.Infeasible",
      '        path = result.save(self.out)\n        job.status = "done"\n        job.result = {'],
     "tests.test_recovery"),
    ("P1-4 PNG written in place", "zimage_consumer/engine.py",
     '            self.image.save(partial, format="PNG", pnginfo=info)',
     '            partial = path\n            self.image.save(partial, format="PNG", pnginfo=info)', "tests.test_recovery"),
    # P1-5: gates
    ("P1-5 zero common tensors", "tools/compare.py",
     '    if result["compared"] == 0:', '    if False:', "tests.test_gate"),
    ("P1-5 PNG not required", "tools/compare.py",
     '    if not result["png_equal"]:', '    if False:', "tests.test_gate"),
    ("P1-5 missing expected item", "tools/compare_runs.py",
     '            reason = "refused by the planner" if item in refusals else "no manifest"\n            row.update(ok=False, problems=[reason])',
     '            row.update(ok=True, problems=[])', "tests.test_gate"),
    ("P1-5 unexpected items accepted", "tools/compare_runs.py",
     '        rows.append({"id": item, "expected": None, "ok": False,',
     '        rows.append({"id": item, "expected": None, "ok": True,', "tests.test_gate"),
    ("P1-5 exact profile not checked", "tools/quality.py",
     '            elif exact_profile(manifest) and not measured[item]["identical"]:',
     '            elif False:', "tests.test_gate"),
    ("P1-5 matrix ignores failures", "tools/budget_matrix.sh",
     "set -euo pipefail", "set -u", "tests.test_gate"),
    ("P1-5 exact matrix ignores failures", "tools/exact_matrix.sh",
     "set -euo pipefail", "set -u", "tests.test_gate"),
    ("P1-5 perf matrix ignores failures", "tools/perf_matrix.sh",
     "set -euo pipefail", "set -u", "tests.test_gate"),
    # P2
    ("P2 metadata unchecked", "zimage_consumer/server.py",
     "                metadata = public_metadata(read_metadata(path))",
     "                metadata = read_metadata(path)", "tests.test_recovery tests.test_p2"),
    ("P2 metadata into markup", "zimage_consumer/ui/index.html",
     '  add("seed ", el("b", "num", r.seed));',
     '  meta.innerHTML += `seed <b class="num">${r.seed}</b>`;', "tests.test_p2"),
    ("P2 mode not validated", "zimage_consumer/server.py",
     '        if clean_profile["dit"] not in WEIGHTS',
     '        if False and clean_profile["dit"] not in WEIGHTS', "tests.test_p2"),
    ("P2 seed as a number", "zimage_consumer/server.py",
     '    return {**request.public(), "seed": str(request.seed)}',
     '    return {**request.public()}', "tests.test_p2"),
    ("P2 fractional seed truncated", "zimage_consumer/engine.py",
     '                if isinstance(value, bool) or isinstance(value, float) and not value.is_integer():',
     '                if False:', "tests.test_p2"),
    ("P2 partial FP8 offered", "zimage_consumer/budget.py",
     '    if not (directory / "CONVERSION_FP8.json").is_file():\n        return None\n'
     '    try:\n        if models.copy_config_problem(snapshot, directory, component):\n            return None\n'
     '        refs = index_directory(directory)\n'
     '        tensors = json.loads((directory / "CONVERSION_FP8.json").read_text(encoding="utf-8")).get("tensors")',
     '    try:\n        if models.copy_config_problem(snapshot, directory, component):\n            return None\n'
     '        refs = index_directory(directory)\n        tensors = None', "tests.test_p2"),
    ("P2 RAM default floor", "zimage_consumer/engine.py",
     "        ram = max(0.5, math.floor((ram_available - 1.0) * 2) / 2)",
     "        ram = max(4.0, math.floor((ram_available - 1.0) * 2) / 2)", "tests.test_p2"),
    ("P2 prompt cache not budgeted", "zimage_consumer/budget.py",
     "                                    + max(0, prompt_cache_entries) * PROMPT_CACHE_BYTES\n",
     "\n", "tests.test_p2"),
    ("P2 tokens unpadded (planner)", "zimage_consumer/budget.py",
     "    return _round_up((height // 16) * (width // 16), SEQ_MULTI_OF) + _round_up(caption_tokens, SEQ_MULTI_OF)",
     "    return (height // 16) * (width // 16) + _round_up(caption_tokens, SEQ_MULTI_OF)", "tests.test_p2"),
    ("P2 tokens unpadded (runtime)", "zimage_consumer/runtime.py",
     "        image_tokens = sum(-(-(int(xi.shape[-1] * xi.shape[-2]) // 4) // 32) * 32 for xi in x)",
     "        image_tokens = sum(int(xi.shape[-1] * xi.shape[-2]) // 4 for xi in x)", "tests.test_p2"),
    ("P2 prompt cache key without environment", "zimage_consumer/runtime.py",
     '"environment": numeric_environment()}', '"environment": None}', "tests.test_p2"),
    ("P2 prompt cache key without file contents", "zimage_consumer/runtime.py",
     '"files": files, "environment"', '"files": None, "environment"', "tests.test_p2"),
    # check before the download
    ("check: Pascal accepted", "zimage_consumer/check.py",
     "        if not runs:", "        if False:", "tests.test_check"),
    ("fetch: no check before the download", "tools/fetch_weights.py",
     "        if not found.ok:", "        if False:", "tests.test_fetch_weights tests.test_check"),
    # second review
    ("R2 research script in the caller's directory", "tools/phase1_pilot.sh",
     'cd "$ROOT"\n', "cd /workspace/z-image-consumer 2>/dev/null || true\n", "tests.test_gate"),
    ("R2 research script goes on after a failure", "tools/phase1_corpus.sh",
     "set -euo pipefail", "set -u", "tests.test_gate"),
    ("R2 campaign goes on after a failure", "tools/phase3_campaign.sh",
     "set -euo pipefail", "set -u", "tests.test_gate"),
    ("R2 budget matrix without the RAM check", "tools/budget_matrix.sh",
     "    $PY tools/budget_report.py $run $run-hr >> logs/bm-matrix.log 2>&1\n", "", "tests.test_gate"),
    ("R2 damaged download kept by the Hub client", "tools/fetch_weights.py",
     "        discard(directory, name)\n", "", "tests.test_fetch_weights"),
    ("R2 oracle deletes the previous stage left in .old", "tools/oracle.py",
     "    check_target(snapshot, directory)\n    recover(snapshot, directory, log)\n    work =",
     "    check_target(snapshot, directory)\n    work =", "tests.test_oracle"),
    ("R2 oracle swap without restore", "tools/oracle.py",
     "        except BaseException:\n            os.replace(old, directory)",
     "        except ZeroDivisionError:\n            os.replace(old, directory)", "tests.test_oracle"),
    ("R2 oracle stage checked by size only", "tools/oracle.py",
     "            if file_sha256(file) != digest:", "            if False:", "tests.test_oracle"),
    ("R2 failed read leaves a pinned cache buffer", "zimage_consumer/streaming.py",
     "            except BaseException:  # not in the cache yet: nothing else would unpin it\n                buffer.close()",
     "            except ZeroDivisionError:\n                buffer.close()", "tests.test_recovery"),
    ("R2 partial pool not released", "zimage_consumer/streaming.py",
     "        except BaseException:  # the ones already pinned are released, not left to the collector\n            self.close()",
     "        except ZeroDivisionError:\n            self.close()", "tests.test_recovery"),
    ("R2 engine close leaves the cache pinned", "zimage_consumer/streaming.py",
     "        for name in list(self.cache):\n            self.cache.pop(name).close()\n        self.host.close()",
     "        self.host.close()", "tests.test_recovery"),
    ("R2 Windows counts of two GPUs mixed", "zimage_consumer/engine.py",
     "        if before is not None and before_uuid == self.uuid:", "        if before is not None:",
     "tests.test_vram_contract"),
    ("R2 prompt cache key from a stale record", "zimage_consumer/runtime.py",
     '    identity = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,\n'
     '                "file_id": [stat.st_dev, stat.st_ino]}',
     '    identity = {}', "tests.test_p2"),
    ("R2 Linux calibration counts other programs", "tools/calibrate.py",
     "        return total, max(0, used_after - used_before - reserved), ",
     "        return total, in_use, ", "tests.test_calibrate"),
    ("R2 calibration with two GPUs mixed", "tools/calibrate.py",
     "    if used_before is not None and used_after is not None and uuid_before == uuid:",
     "    if used_before is not None and used_after is not None:", "tests.test_calibrate"),
    # after the second review
    ("R3 an image without a plan is skipped", "tools/budget_report.py",
     '                unplanned.append(f"{Path(directory).name}/{path.parent.name}")\n', "", "tests.test_gate"),
    ("R3 exact matrix: old marker removed after the first command", "tools/exact_matrix.sh",
     "# The old marker goes first: if anything below fails, none is left to be taken for this run's.\n"
     "rm -f logs/ex-matrix.done logs/ex-matrix.log\n"
     "CORPUS_IDS=$($PY -c \"import json,sys; sys.path.insert(0,'tools'); from capture import expand_corpus; \\\n"
     "print(' '.join(i['id'] for i in expand_corpus(json.load(open('benchmarks/corpus.json',encoding='utf-8')))))\")\n",
     "CORPUS_IDS=$($PY -c \"import json,sys; sys.path.insert(0,'tools'); from capture import expand_corpus; \\\n"
     "print(' '.join(i['id'] for i in expand_corpus(json.load(open('benchmarks/corpus.json',encoding='utf-8')))))\")\n"
     "rm -f logs/ex-matrix.done logs/ex-matrix.log\n", "tests.test_gate"),
    # after the release review
    ("R4 an interrupted download counts nothing it holds", "zimage_consumer/check.py",
     "        need = 0 if weights_present else max(0, DOWNLOAD_PEAK_BYTES - downloaded_bytes)",
     "        need = 0 if weights_present else DOWNLOAD_PEAK_BYTES", "tests.test_check"),
    ("R4 the staging area is not counted", "zimage_consumer/check.py",
     "        held += sum(path.stat().st_size for path in staging.rglob(\"*\") if path.is_file())\n",
     "        held += 0\n", "tests.test_check"),
    ("R4 a complete snapshot asks the Hub again", "tools/fetch_weights.py",
     "    if complete_offline(output, manifest):", "    if False:", "tests.test_fetch_weights"),
    ("R4 offline completeness without the digests", "tools/fetch_weights.py",
     "\n            and all(still_done(output, name, record) for name, record in files.items()))", ")",
     "tests.test_fetch_weights"),
    ("R4 a busy port is a traceback", "zimage_consumer/server.py",
     "    except OSError as error:\n        raise SystemExit(", "    except ImportError as error:\n        raise SystemExit(",
     "tests.test_requests"),
    ("R4 a prompt that is not text", "zimage_consumer/engine.py",
     "        if not isinstance(self.prompt, str):\n            raise ValueError(\"the prompt must be text\")\n", "",
     "tests.test_requests"),
    ("R4 infinite or NaN budgets", "zimage_consumer/engine.py",
     "not isinstance(value, (int, float)) or not math.isfinite(value)", "not isinstance(value, (int, float))",
     "tests.test_requests"),
    ("R4 an overflow is not a bad request", "zimage_consumer/server.py",
     "        except (ValueError, KeyError, TypeError, OverflowError) as error:",
     "        except (ValueError, KeyError, TypeError) as error:", "tests.test_requests"),
    ("R4 a bug drops the connection", "zimage_consumer/server.py",
     "        except Exception as error:  # a bug: answer it rather than drop the connection",
     "        except ImportError as error:", "tests.test_requests"),
    # after the final review
    ("R5 every file of the snapshot counts as held", "zimage_consumer/check.py",
     "    for name, entry in (record.get(\"files\") or {}).items():\n"
     "        path = snapshot / name\n"
     "        if isinstance(entry, dict) and entry.get(\"done\") and path.is_file():\n"
     "            held += path.stat().st_size\n",
     "    if snapshot.is_dir():\n"
     "        held += sum(path.stat().st_size for path in snapshot.rglob(\"*\") if path.is_file())\n",
     "tests.test_check"),
    ("R5 a staging area on another disk counts", "zimage_consumer/check.py",
     "    if staging.is_dir() and _device(staging) == _device(snapshot):",
     "    if staging.is_dir():", "tests.test_check"),
    ("R5 the engine is built before the port is held", "zimage_consumer/server.py",
     "    local = host in (\"127.0.0.1\", \"localhost\", \"::1\")\n",
     "    make_engine()\n    local = host in (\"127.0.0.1\", \"localhost\", \"::1\")\n", "tests.test_requests"),
    # the planner chooses the transformer's streaming slots (exp/slots)
    ("S1 fewer slots without the margin", "zimage_consumer/budget.py",
     'candidate["seconds"]["total"] < best["seconds"]["total"] * (1 - relative) - absolute',
     'candidate["seconds"]["total"] < best["seconds"]["total"]', "tests.test_slots"),
    ("S2 the slots are not charged to the VRAM budget", "zimage_consumer/budget.py",
     "        fixed = base_bytes + slots * unit_bytes + work_bytes",
     "        fixed = base_bytes + unit_bytes + work_bytes", "tests.test_slots"),
    ("S3 the engine ignores the planned slots", "zimage_consumer/engine.py",
     '        self.runtime.configure_slots(plan["runtime"]["slots"])\n', "", "tests.test_slots"),
    ("S4 the text encoder follows the transformer's slots", "zimage_consumer/runtime.py",
     "        self.dit_slots = int(slots)", "        self.dit_slots = self.slots = int(slots)", "tests.test_slots"),
    ("S5 the loader takes a slot before it is released", "zimage_consumer/budget.py",
     "ready = disk_free = max(disk_free, slot_released[slot])", "ready = disk_free", "tests.test_slots"),
    ("S6 no synchronization at the context refiner", "zimage_consumer/budget.py",
     "            sync = not first and index == len(inventory.refiners) - 1",
     "            sync = False", "tests.test_slots"),
    ("S7 one staging buffer counted as two", "zimage_consumer/budget.py",
     "    base = machine.base_rss + (staging - STAGING) * inventory.staging_unit\n",
     "    base = machine.base_rss\n", "tests.test_slots"),
    # groups of images (docs/multi-image.md)
    ("M1 no turn before a unit: one image runs ahead", "zimage_consumer/runtime.py",
     "                group.current().pass_turn()\n", "", "tests.test_group"),
    ("M1 a streamed unit released after the first image", "zimage_consumer/runtime.py",
     "                        current[\"held\"][unit] = current[\"participants\"]",
     "                        current[\"held\"][unit] = 1", "tests.test_group"),
    ("M1 one context refiner state for the whole group", "zimage_consumer/runtime.py",
     "        image = None if worker is None else worker.index", "        image = None", "tests.test_group"),
    ("M1 the group's images share one seed", "zimage_consumer/engine.py",
     "            def run(pipe):\n"
     "                output = pipe(prompt=request.prompt, height=request.height, width=request.width,\n"
     "                              num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=generator(request.seed),",
     "            def run(pipe):\n"
     "                output = pipe(prompt=request.prompt, height=request.height, width=request.width,\n"
     "                              num_inference_steps=STEPS, guidance_scale=GUIDANCE,"
     " generator=generator(requests[0].seed),", "tests.test_group"),
    ("M1 the group's images batched in one call", "zimage_consumer/engine.py",
     "            def run(pipe):\n"
     "                output = pipe(prompt=request.prompt, height=request.height, width=request.width,\n"
     "                              num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=generator(request.seed),",
     "            def run(pipe):\n"
     "                output = pipe(prompt=[r.prompt for r in requests], height=request.height, width=request.width,\n"
     "                              num_inference_steps=STEPS, guidance_scale=GUIDANCE,"
     " generator=[generator(r.seed) for r in requests],", "tests.test_group"),
    ("M1 the other images' state not reserved", "zimage_consumer/budget.py",
     "    return (images - 1) * IMAGE_STATE_BYTES_PER_TOKEN * tokens + images * IMAGE_THREAD_BYTES",
     "    return 0", "tests.test_group"),
    # groups with the planner's slots (exp/slots merged)
    ("M2 a group's launches counted once", "zimage_consumer/budget.py",
     "    launch = images * machine.launch_s", "    launch = machine.launch_s", "tests.test_group"),
    ("M2 the planner's layout without the group's state", "zimage_consumer/budget.py",
     "reserve=lambda t: activation_reserve(t) + group_reserve(t, images)\n",
     "reserve=lambda t: activation_reserve(t)\n", "tests.test_group"),
    ("M1 a barrier that does not wait", "zimage_consumer/group.py",
     "                if group is None and all(i in arrived or not self.alive[i] for i in range(self.count)):",
     "                if group is None:", "tests.test_group"),
    # compressed weights (docs/compression.md, exp/df11)
    ("C1 a slot without the slack of the decode in place", "zimage_consumer/streaming.py",
     "self.slot_bytes = max(self.device_bytes, _round_up(reach + self.packed_bytes, DEVICE_ALIGN))",
     "self.slot_bytes = max(self.device_bytes, _round_up(reach + self.packed_bytes, DEVICE_ALIGN) - DEVICE_ALIGN)",
     "tests.test_lossless"),
    ("C2 the converter does not check its decode", "tools/convert_lossless.py",
     "                if entry[\"decoded_sha256\"] != entry[\"source_sha256\"]:", "                if False:",
     "tests.test_lossless"),
    ("C3 a compressed tensor without its parts", "zimage_consumer/weights.py",
     "        if missing:\n            raise CorruptCheckpoint", "        if False:\n            raise CorruptCheckpoint",
     "tests.test_lossless"),
    ("C4 parts of another size decoded", "zimage_consumer/compress.py",
     "    if _nbytes(out) % 2 or wrong or _nbytes(parts[\"words\"]) < PADDING_WORDS * 4:", "    if False:",
     "tests.test_compress"),
    ("C5 another format offered", "zimage_consumer/budget.py",
     "        if record.get(\"format\") != FORMAT:\n            return None\n", "", "tests.test_lossless"),
    ("C6 a copy that lacks tensors offered", "zimage_consumer/budget.py",
     "        if original is not None and set(index_directory(original, packed=False)) != set(refs):",
     "        if False:", "discover -s tests -p test_lossless_quarantine.py"),
    ("C7 the planner's slot is not the runtime's", "zimage_consumer/budget.py",
     "        reach = max(reach, places[ref.name] + ref.nbytes - first)",
     "        reach = max(reach, places[ref.name] - first)", "tests.test_lossless"),
    ("C8 the planner ignores the decode", "zimage_consumer/budget.py",
     "        return item.decode_bytes / self.decode_Bps", "        return 0.0", "tests.test_lossless_plan"),
    ("C9 a decode beside a block does not slow it", "zimage_consumer/budget.py",
     "                    compute_free += machine.decode_contention * overlap",
     "                    compute_free += 0.0 * overlap", "tests.test_lossless_plan"),
    ("C10 the longer slots are not charged", "zimage_consumer/budget.py",
     "    work += slots * (max(u.slot for u in blocks) - unit_bytes)\n", "", "tests.test_lossless_plan"),
    ("C11 other weights cost no rebuild", "zimage_consumer/budget.py",
     "            switch = loaded is not None and (loaded[\"dit\"], loaded[\"text\"]) != (dit, text)",
     "            switch = False", "tests.test_lossless_plan"),
    ("C12 the groups after the first forget its weights", "zimage_consumer/budget.py",
     "                         \"loaded\": {\"dit\": previous[\"dit\"], \"text\": previous[\"text\"]},\n", "",
     "tests.test_lossless_plan"),
    ("C13 the engine loads bf16 for a compressed plan", "zimage_consumer/engine.py",
     "        if kind == \"bf16\":\n            return None", "        if kind != \"fp8\":\n            return None",
     "tests.test_lossless_plan"),
    ("C14 the compressed copy's disk not counted after the download", "zimage_consumer/check.py",
     "            after = free_disk_bytes - (0 if weights_present else max(0, SNAPSHOT_BYTES - downloaded_bytes))",
     "            after = free_disk_bytes", "tests.test_check"),
    # MM: the model manager (docs/models.md): what it may delete or write, the digests, the
    # disk, and which weights each mode may use.
    ("MM1 a partial file removed outside the staging area", "zimage_consumer/downloads.py",
     "        if not self._inside(part, staging) or not (staging / MARKER).exists():",
     "        if False:", "tests.test_models"),
    ("MM2 an unmarked staging area used", "zimage_consumer/downloads.py",
     "        if not self._inside(part, staging) or not (staging / MARKER).exists():",
     "        if not self._inside(part, staging):", "tests.test_models"),
    ("MM3 a file placed outside the models directory", "zimage_consumer/downloads.py",
     "        if not self._inside(final, self.registry.root):", "        if False:", "tests.test_models"),
    ("MM4 a download with a wrong digest kept", "zimage_consumer/downloads.py",
     "        if expected and actual != expected:", "        if False:", "tests.test_models"),
    ("MM5 verify passes a changed file", "zimage_consumer/models.py",
     "            problems[file.path] = None if actual == expected else",
     "            problems[file.path] = None if True else", "tests.test_models"),
    ("MM6 a full disk not refused", "zimage_consumer/downloads.py",
     "        if free < peak + self.keep_free:", "        if False:", "tests.test_models"),
    ("MM7 the disk check forgets the tasks queued before", "zimage_consumer/downloads.py",
     "        peak = self.registry.plan_bytes([*before, *plan], full=full)[2]",
     "        peak = self.registry.plan_bytes(plan, full=full)[2]", "tests.test_models"),
    ("MM8 the disk check ignores what partial files hold", "zimage_consumer/models.py",
     "                new = max(0, sum(f.size or 0 for f in left) - partial)",
     "                new = sum(f.size or 0 for f in left)", "tests.test_models"),
    ("MM9 the disk not checked again when the task starts", "zimage_consumer/downloads.py",
     "            self._check_disk(left)  # files written since it was queued",
     "            pass  # files written since it was queued", "tests.test_models"),
    ("MM10 the engine lets exact run on any installed kind", "zimage_consumer/engine.py",
     "        allowed = models.EXACT_KINDS if mode == \"exact\" else models.PLANNER_KINDS",
     "        allowed = models.PLANNER_KINDS", "tests.test_models"),
    ("MM11 the registry calls exact ready on any kind", "zimage_consumer/models.py",
     "        allowed = EXACT_KINDS if mode == \"exact\" else PLANNER_KINDS",
     "        allowed = PLANNER_KINDS", "tests.test_models"),
    ("MM12 the planner ignores what is installed", "zimage_consumer/budget.py",
     "    if allowed is not None:\n        dits = [k for k in dits if k in allowed.get(\"dit\", ())]",
     "    if False:\n        dits = [k for k in dits if k in allowed.get(\"dit\", ())]", "tests.test_models"),
    ("MM13 FP8 offered in exact mode", "zimage_consumer/budget.py",
     "    if mode == \"performance\" and fp8 is not None:", "    if fp8 is not None:",
     "tests.test_models tests.test_lossless_plan"),
    ("MM14 model installs answered beyond loopback", "zimage_consumer/server.py",
     "                if not self.hosts:  # listening beyond this computer", "                if False:  #",
     "tests.test_models"),
    ("MM15 a task seen finished before it is among the recent", "zimage_consumer/downloads.py",
     "            try:\n                self.summary(fresh=True)",
     "            task.status = status\n            try:\n                self.summary(fresh=True)",
     "tests.test_models"),
    # MR: the model manager after 0.2.0's external review (its items 1, 4, 6, 7, 8 and 11).
    ("MR1 a kept file trusted by its size", "zimage_consumer/downloads.py",
     "        if not file.sha256 and not file.git_blob:\n            return True\n",
     "        return True\n", "tests.test_models_review"),
    ("MR4 a record written back without the lock", "zimage_consumer/models.py",
     "        with file_lock(self.root / (STATE_FILE + \".lock\")):",
     "        with open(os.devnull):", "tests.test_models_review"),
    ("MR6 a cancelled cast leaves its subprocess's temporaries", "zimage_consumer/downloads.py",
     "                for leftover in (written, tensors, *(p.with_name(p.name + \".tmp\") for p in (written, tensors))):",
     "                for leftover in (written, tensors):", "tests.test_models_review"),
    ("MR7 a resume counts the files in place again", "zimage_consumer/models.py",
     "            left = [f for f in comp.download_files if not self.in_place(f, done)]",
     "            left = list(comp.download_files)", "tests.test_models_review"),
    ("MR8 the full measure without the bf16 transformer", "zimage_consumer/downloads.py",
     "        if not {\"transformer-bf16\", \"text-encoder-bf16\"} <= installed:",
     "        if not self.registry.mode_ready(\"exact\"):", "tests.test_models_review"),
    ("MR11a ConvRot's config not in the registry", "zimage_consumer/models.py",
     "               File(f\"{S}-convrot/transformer/config.json\"),\n", "", "tests.test_models_review"),
    ("MR11b ConvRot offered to the engine without its config", "zimage_consumer/models.py",
     "        if copy_config_problem(snapshot, directory, \"transformer\"):\n"
     "            return None\n", "", "tests.test_models_review tests.test_models_rereview"),
    # RR: the model manager after 0.2.0's external re-review (its findings 1-4).
    ("RR1a the disk not checked again once the kept files are hashed", "zimage_consumer/downloads.py",
     "        if left:\n            self._check_disk_from(task, comp,",
     "        if False:\n            self._check_disk_from(task, comp,", "tests.test_models_rereview"),
    ("RR1b damaged shards priced one at a time", "zimage_consumer/models.py",
     "                added += (file.size or 0) - held", "                added += 0",
     "tests.test_models_rereview"),
    ("RR2 the local repair's digests reach the task before it succeeds", "zimage_consumer/downloads.py",
     "        digests, checked = {}, set()  # the task's only once the repair succeeds",
     "        digests, checked = task.digests, task.checked", "tests.test_models_rereview"),
    ("RR3a a metadata repair priced as the whole import", "zimage_consumer/models.py",
     "        if not full and (own := self.local_repair(comp)):",
     "        if False and (own := self.local_repair(comp)):", "tests.test_models_rereview"),
    ("RR3b the import not checked again after a local repair gave up", "zimage_consumer/downloads.py",
     "                self._check_disk_from(task, comp, reason=f\"{comp.id}: the whole import runs\", full=True)\n",
     "", "tests.test_models_rereview"),
    ("RR4a ConvRot judged by the shards that remain", "zimage_consumer/models.py",
     "        if isinstance(tensors, dict) and any(name not in refs for name in tensors):",
     "        if False:", "tests.test_models_rereview"),
    ("RR4b the planner ignores the manager's record", "zimage_consumer/models.py",
     "            if any(not registry.path(name).is_file() for name in files if not name.startswith(STAGING)):",
     "            if False:", "tests.test_models_rereview"),
    ("RR4c a config without the inventory's keys accepted", "zimage_consumer/models.py",
     "        isinstance(config.get(key), int) and not isinstance(config.get(key), bool) and config[key] >= 0",
     "        True", "tests.test_models_rereview tests.test_copy_configs"),
    # R3: after 0.2.0's third external re-review (its P1 and three P2, and their neighbours).
    ("R3-1a an FP8 copy's config not compared with the base", "zimage_consumer/budget.py",
     "        if models.copy_config_problem(snapshot, directory, component):\n            return None\n"
     "        refs = index_directory(directory)\n", "        refs = index_directory(directory)\n",
     "tests.test_copy_configs"),
    ("R3-1b a DF11 copy's config not compared with the base", "zimage_consumer/budget.py",
     "        if models.copy_config_problem(snapshot, directory, component):\n            return None\n"
     "        stored = index_directory(directory, packed=False)\n",
     "        stored = index_directory(directory, packed=False)\n", "tests.test_copy_configs"),
    ("R3-1c a copy's config judged by its keys alone", "zimage_consumer/models.py",
     "    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):\n        return f\"differs from the base snapshot's {name} config\"",
     "    if False:\n        return f\"differs from the base snapshot's {name} config\"", "tests.test_copy_configs"),
    ("R3-1d Verify skips a copy's config", "zimage_consumer/models.py",
     "            if path.name in own_files(comp):  # a copy's config (and ConvRot's index)\n"
     "                problems[file.path] = own_file_problem(self, comp, path, recorded.get(file.path))\n"
     "                continue\n", "", "tests.test_copy_configs"),
    ("R3-1e the runtime builds a copy from its config unchecked", "zimage_consumer/runtime.py",
     "                if problem:\n                    raise ValueError(f\"the {name} weights in",
     "                if False:\n                    raise ValueError(f\"the {name} weights in", "tests.test_copy_configs"),
    ("R3-1f a copy's config repaired by the whole conversion", "zimage_consumer/models.py",
     "    if comp.kind in (\"lossless\", \"fp8\") and source_of(comp).kind == \"convert\":\n        return COPY_OWN",
     "    if False:\n        return COPY_OWN", "tests.test_copy_configs"),
    ("R3-1g ConvRot's config judged by its keys alone", "zimage_consumer/models.py",
     "        if copy_config_problem(snapshot, directory, \"transformer\"):\n",
     "        if not transformer_config_ok(json.loads((directory / \"config.json\").read_text(encoding=\"utf-8\"))):\n",
     "tests.test_copy_configs"),
    ("R3-2a a staged source reused on its length", "zimage_consumer/downloads.py",
     "                if self._staged_ok(task, file, final):", "                if True:", "tests.test_convrot_staging"),
    ("R3-2b the staged downloads charged again", "zimage_consumer/models.py",
     "                held += file.size", "                held += 0", "tests.test_convrot_staging"),
    ("R3-2c a staged file found wrong downloaded without the disk checked", "zimage_consumer/downloads.py",
     "                self._check_disk_from(task, comp, reason=f\"{file.path} to download again\", full=True)\n",
     "", "tests.test_convrot_staging"),
    ("R3-2d --convrot-dir planned as given", "zimage_consumer/budget.py",
     "        convrot_dir = models.convrot_component(args.snapshot, args.convrot_dir)",
     "        convrot_dir = args.convrot_dir", "tests.test_convrot_staging"),
    ("R3-2e a conversion's sources read unchecked", "zimage_consumer/downloads.py",
     "            self._check_sources(task, comp, source.requires)\n            with self._exclusive(task, drop=True):",
     "            with self._exclusive(task, drop=True):", "tests.test_convrot_staging"),
    ("R3-2f a pack downloads the original to repair a copy's config", "zimage_consumer/models.py",
     "            direct = [c for c in choices if self.local_repair(c)] or \\\n",
     "            direct = [] or \\\n", "tests.test_copy_configs"),
    # 0.2.0's request panel (docs/ui.md): the computer's name, the page's ids, the preview
    ("UI1 the header names the computer", "zimage_consumer/ui/index.html",
     '  $("device").textContent = info.setup ? "models not installed yet" : "";',
     '  $("device").textContent = info.setup ? "models not installed yet" : `profile: ${info.machine}`;',
     "tests.test_ui_page"),
    ("UI2 the script reads an id the page lost", "zimage_consumer/ui/index.html",
     '<div class="estimate waiting" id="estimate"', '<div class="estimate waiting" id="eta"', "tests.test_ui_page"),
    ("UI3 the preview asks CUDA for the GPU's name", "tools/ui_preview.py",
     "    def info(self):\n        common =", "    def _info(self):\n        common =", "tests.test_ui_page"),
    # PG: 0.2.0's prompt fix, one ConvRot graph for every caption length and size.
    ("PG1 the token dimension static: one graph per caption length", "zimage_consumer/compiled.py",
     "        if self.dynamic:\n            mark_tokens(x, freqs_cis)\n", "", "tests.test_compiled"),
    ("PG2 the blocks static by default", "zimage_consumer/compiled.py",
     "act_group=0, rotate=0, kitchen=False, dynamic=True):", "act_group=0, rotate=0, kitchen=False, dynamic=False):",
     "tests.test_compiled"),
    ("PG3 the planner prices a graph per token count", "zimage_consumer/budget.py",
     "    return {COMPILED_GRAPH}",
     "    image = _round_up((height // 16) * (width // 16), SEQ_MULTI_OF)\n"
     "    return {image, dit_tokens(width, height, caption_tokens)}",
     "tests.test_performance_profiles tests.test_compiled"),
    # External review 5: the mutant returned the integers themselves, which the planner
    # never looks up, so the plan stayed right; now a legacy record counts as the dynamic
    # graph in the cache, the bug a user would see (a cached compile priced, not a cold one).
    ("PG4 the record of 0.2.0's static graphs taken for the dynamic one", "zimage_consumer/precompile.py",
     "    if budget.COMPILED_GRAPH not in record[\"graphs\"]:\n",
     "    if not any(type(key) is int or key == budget.COMPILED_GRAPH for key in record[\"graphs\"]):\n",
     "tests.test_performance_profiles tests.test_precompile"),
    ("PG5 the token range short of the largest image", "zimage_consumer/compiled.py",
     "MAX_TOKENS = 32768", "MAX_TOKENS = 16384", "tests.test_compiled"),
    ("PG6 the token range unbounded", "zimage_consumer/compiled.py",
     "    torch._dynamo.mark_dynamic(x, 1, min=MIN_ROWS, max=MAX_TOKENS)",
     "    torch._dynamo.mark_dynamic(x, 1)", "tests.test_compiled"),
    # PC: the compile at install time (zimage_consumer.precompile), Triton's FP fusion and the console.
    ("PC1 the install-time check skips the noise refiners' token counts", "zimage_consumer/precompile.py",
     "        counts.add(budget.dit_tokens(width, height, 0))\n", "", "tests.test_precompile"),
    ("PC2 the install-time check skips the custom sizes' extremes", "zimage_consumer/precompile.py",
     "EXTREMES = ((256, 256), (256, 2048), (2048, 256))", "EXTREMES = ((256, 2048),)", "tests.test_precompile"),
    ("PC3 Triton's check ends without the compile", "zimage_consumer/downloads.py",
     "            if task.kind != \"compile\":\n",
     "            if task.kind not in (\"compile\", \"triton\"):\n", "tests.test_precompile"),
    ("PC4 a failed compile queued again", "zimage_consumer/downloads.py",
     ["            if task.kind != \"compile\":\n", "        if not state[\"needed\"] or state[\"error\"]:\n"],
     ["            if True:\n", "        if not state[\"needed\"]:\n"], "tests.test_precompile tests.test_ext6_compile.Readiness"),
    ("PC5 a compile for another PyTorch or Triton taken as this one's", "zimage_consumer/precompile.py",
     "    if (record.get(\"torch\"), record.get(\"triton\")) != versions():\n"
     "        return None, \"PyTorch or Triton changed since the compile\"\n", "",
     "tests.test_precompile tests.test_performance_profiles tests.test_codex_engine"),
    ("PC6 the check with one graph per token count not seen", "zimage_consumer/compiled.py",
     "        return self.compiles - before\n\n    def warm(", "        return 0\n\n    def warm(", "tests.test_compiled"),
    ("PC7 Triton's FP fusion left to Triton's default", "zimage_consumer/__init__.py",
     'os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")', "", "tests.test_precompile"),
    ("PC8 every inductor warning kept off the console", "zimage_consumer/compiled.py",
     "        for text in QUIET_WARNINGS:\n            if text in message:\n",
     "        for text in QUIET_WARNINGS:\n            if True:\n", "tests.test_precompile"),
    ("PC9 the check's copies lose the weights' Parameter type", "zimage_consumer/compiled.py",
     "                if isinstance(t, torch.nn.Parameter):\n", "                if False:\n", "tests.test_compiled"),
    # The warm-up at start (docs/performance.md#the-warm-up-at-start).
    ("WU1 the first compiled call not recorded", "zimage_consumer/compiled.py",
     "        if self.spec is None:\n", "        if False:\n", "tests.test_compiled tests.test_warmup"),
    ("WU2 the warm-up's weights not Parameters", "zimage_consumer/compiled.py",
     "        if spec[\"parameter\"]:\n", "        if False:\n", "tests.test_compiled"),
    ("WU3 the warm-up's inputs made outside inference mode", "zimage_consumer/compiled.py",
     "    with torch.inference_mode(spec[\"inference\"]):\n", "    with torch.inference_mode(False):\n",
     "tests.test_compiled"),
    ("WU4 the warm-up's token dimension left static", "zimage_consumer/compiled.py",
     "            if self.dynamic:\n                mark_tokens(x, freqs)\n", "", "tests.test_compiled"),
    ("WU5 the planner still prices the graph's start after the warm-up", "zimage_consumer/engine.py",
     "                self.compiled_keys.add(budget.COMPILED_GRAPH)\n", "", "tests.test_warmup"),
    ("WU6 an image asked for during the warm-up does not wait", "zimage_consumer/engine.py",
     "        with self.lock:\n            if budget.COMPILED_GRAPH in self.compiled_keys:  # an image took the lock first\n",
     "        with threading.Lock():\n            if budget.COMPILED_GRAPH in self.compiled_keys:  # an image took the lock first\n",
     "tests.test_warmup"),
    ("WU7 a call recorded for another PyTorch or Triton used", "zimage_consumer/precompile.py",
     "    return _call_of(load(compile_dir)[0])\n", "    return _call_of(read_record(compile_dir))\n",
     "tests.test_warmup"),
    ("WU8 a graph compiled before the warm-up never gets its call", "zimage_consumer/engine.py",
     "        if not new and (call is None or call == recorded):\n", "        if not new:\n", "tests.test_warmup"),
    ("WU9 the page not told while it warms up", "zimage_consumer/server.py",
     "                \"warming\": self.warming(),\n", "                \"warming\": False,\n", "tests.test_warmup"),
    ("WU10 a failed warm-up taken for a warm graph", "zimage_consumer/engine.py",
     "                self.warm_state = {\"state\": \"failed\", \"seconds\"",
     "                self.compiled_keys.add(budget.COMPILED_GRAPH)\n"
     "                self.warm_state = {\"state\": \"failed\", \"seconds\"", "tests.test_warmup"),
    ("WU11 models compile done already without the warm-up's call", "zimage_consumer/precompile.py",
     "    if not force and state(engine.compile_dir) == \"compiled\":\n",
     "    from . import budget\n    if not force and budget.COMPILED_GRAPH in engine.compiled_cached():\n",
     "tests.test_warmup"),
    ("WU12 the runtime's first build priced as a rebuild", "zimage_consumer/engine.py",
     "            cost = self.machine.build_s if self.runtime is None and not replacing else self.machine.rebuild_s\n",
     "            cost = self.machine.rebuild_s\n", "tests.test_warmup"),
    # The RAM measure (docs/performance.md#memory, docs/evidence/ram-peak).
    ("RP1 the private peak not sampled", "zimage_consumer/engine.py",
     "        self.private_peak = max(self.private_peak, _private_bytes(info))\n", "", "tests.test_measure_window"),
    ("RP2 the start of the window reported as its peak", "zimage_consumer/engine.py",
     "\"process_rss_start_GiB\": round(rss.start / 2**30, 2)", "\"process_rss_start_GiB\": round(rss.peak / 2**30, 2)",
     "tests.test_measure_window"),
    ("RP3 Windows' commit charge not read", "zimage_consumer/engine.py",
     "    private = getattr(info, \"private\", None)\n", "    private = None\n", "tests.test_measure_window"),
    ("RP4 a request's private peak only its last attempt's", "zimage_consumer/engine.py",
     "\"process_rss_peak_GiB\",\n         \"process_private_peak_GiB\")", "\"process_rss_peak_GiB\")",
     "tests.test_runtime_rereview"),
    ("RP5 the quality tool's SSIM blurred along one axis", "tools/quality.py",
     "        return F.conv2d(F.conv2d(t, g[None, None, :, None]), g[None, None, None, :])\n",
     "        return F.conv2d(t, g[None, None, :, None])\n", "tests.test_gate"),
    ("RP6 RAM held before an image not counted in its plan", "zimage_consumer/engine.py",
     "        machine = replace(self.machine, base_rss=self.machine.base_rss + held) if held else self.machine\n",
     "        machine = self.machine\n", "tests.test_held_ram"),
    ("RP7 nothing released before an image", "zimage_consumer/engine.py",
     "        release_host_memory()\n        plan = self._admitted(requests)\n", "        plan = self._admitted(requests)\n",
     "tests.test_held_ram"),
    ("RP8 the RAM cache counted as held", "zimage_consumer/engine.py",
     "        return rss - self.start_rss - self.credit - cache - prompts, rss, cache, prompts\n",
     "        return rss - self.start_rss - self.credit - prompts, rss, cache, prompts\n", "tests.test_held_ram"),
    ("RP9 a smaller cache given back only inside the image", "zimage_consumer/engine.py",
     "        if target < held:\n            runtime.configure_cache(", "        if False:\n            runtime.configure_cache(",
     "tests.test_held_ram"),
    # 0.2.0's Codex review of 8052d6a, the engine's findings (tests/test_codex_engine.py).
    ("CX-E2 no runtime: the RSS above the base not counted", "zimage_consumer/engine.py",
     "        return rss - self.start_rss - self.credit - cache - prompts, rss, cache, prompts\n",
     "        return (rss - self.start_rss - self.credit - cache - prompts if self.runtime is not None else 0), rss, "
     "cache, prompts\n", "tests.test_held_ram tests.test_codex_engine"),
    ("CX-E3 a switch of weights keeps the outgoing runtime into the measure", "zimage_consumer/engine.py",
     "            self.drop_runtime()\n            release_host_memory()\n            return True\n",
     "            return True\n", "tests.test_held_ram"),
    ("CX-E4a a compile run again keeps the earlier run's mark", "zimage_consumer/precompile.py",
     "    set_validated(engine.compile_dir, None)\n", "", "tests.test_codex_engine"),
    ("CX-E4b the compile marked before its check's outcome", "zimage_consumer/precompile.py",
     "    if compiled:\n        report[\"error\"] = (",
     "    mark(engine.compile_dir, {\"counts\": 0, \"entries\": entries}, call=blocks.spec or None)\n"
     "    if compiled:\n        report[\"error\"] = (",
     "tests.test_codex_engine"),
    ("CX-E4c a graph never checked taken for the compile", "zimage_consumer/precompile.py",
     "    if why is None and not validated(record):\n", "    if False:\n", "tests.test_codex_engine"),
    # CX-E4d (an image keeps the mark of a compile for other versions) retired with external
    # review 6: precompile.load trusts no record of other versions, so the image's own check
    # went; PC5 removes load's version check, and test_codex_engine sees the mark kept.
    ("CX-E4e an image's missing call taken for a finished compile", "zimage_consumer/precompile.py",
     # All three checks: the mark's own (external review 5) also refuse a record without the call.
     ["    elif recorded_call(engine.compile_dir) is None:\n",
      "(\"the record has no call for the warm-up\" if _call_of(record) is None\n",
      "                       if call is not None and _call_of(record) != call\n"],
     ["    elif False:\n", "(\"the record has no call for the warm-up\" if False\n",
      "                       if False\n"], "tests.test_codex_engine"),
    ("CX-E5 the warm-up beside a task that holds the GPU", "zimage_consumer/server.py",
     "            with self.gpu_lock:\n                warm(on_change=self.notify)\n",
     "            with contextlib.nullcontext():\n                warm(on_change=self.notify)\n",
     "tests.test_codex_engine"),
    ("CX-E6a another inductor cache directory taken for the compile's", "zimage_consumer/precompile.py",
     "    if not _same_path(record[\"inductor\"], directory):\n", "    if False:\n", "tests.test_codex_engine"),
    ("P3-3 the same cache directory by a link taken for another", "zimage_consumer/precompile.py",
     "os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(os.path.realpath(str(b)))",
     "os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))",
     "tests.test_codex_engine"),
    ("CX-E6b a cleared inductor cache taken for the compile's", "zimage_consumer/precompile.py",
     "    if any(not (directory / entry).is_file() for entry in record[\"entries\"]):\n", "    if False:\n",
     "tests.test_codex_engine"),
    ("CX-E6c another GPU taken for the compile's", "zimage_consumer/precompile.py",
     "    if record.get(\"device\") != now:\n",
     "    if False:\n", "tests.test_codex_engine"),
    ("CX-E6d a record of an earlier build trusted for its cache", "zimage_consumer/precompile.py",
     "    if record.get(\"inductor\") is None or record.get(\"entries\") is None or record.get(\"keys\") is None:\n",
     "    if False:\n",
     "tests.test_codex_engine"),
    ("CX-E6e PyTorch's default cache taken for the user's", "zimage_consumer/engine.py",
     "USER_INDUCTOR_CACHE = _USER_INDUCTOR_CACHE\n", "USER_INDUCTOR_CACHE = os.environ.get(\"TORCHINDUCTOR_CACHE_DIR\")\n",
     "tests.test_codex_engine"),
    ("CX-E7 a record without the warm-up's call shown as compiled", "zimage_consumer/precompile.py",
     "    if why is None and _call_of(record) is None:\n", "    if False:\n", "tests.test_codex_engine"),
    ("CX-E8a a record that is not an object read as one", "zimage_consumer/precompile.py",
     "    if not isinstance(record, dict):\n        return None\n", "", "tests.test_codex_engine"),
    ("CX-E8b graphs not a list read as one", "zimage_consumer/precompile.py",
     "    if not isinstance(record.get(\"graphs\"), list):\n        return None\n", "", "tests.test_codex_engine"),
    ("CX-E8c cache entries of the wrong type read as paths", "zimage_consumer/precompile.py",
     "        if value is not None and not (isinstance(value, list) and all(isinstance(e, str) for e in value)):\n",
     "    if False:\n", "tests.test_codex_engine"),
    ("CX-E15 a retried request starts at its retry", "zimage_consumer/engine.py",
     "    if isinstance(failed_memory.get(\"process_rss_start_GiB\"), (int, float)):\n", "    if False:\n",
     "tests.test_codex_engine"),
    ("CX-E16 the compiled blocks wait for CUDA on the CPU", "zimage_consumer/compiled.py",
     "            if out.is_cuda:  # the compile's time", "            if True:  # the compile's time",
     "tests.test_codex_engine"),
    # CX-U: 0.2.0's Codex review, the page, the preview and these controls.
    ("CX-U1 budgets saved without a preset taken as Balanced", "zimage_consumer/ui/index.html",
     'if (!PRESETS[stored.preset]) stored.preset = Number.isFinite(stored.vram) && Number.isFinite(stored.ram) ? "custom" : DEFAULT_PRESET;\n',
     'if (!PRESETS[stored.preset]) stored.preset = DEFAULT_PRESET;\n', "tests.test_ui_page"),
    ("CX-U2 a Custom budget above a slider's end replaced by Balanced at start", "zimage_consumer/ui/index.html",
     "  else if (settings.vram === null || settings.ram === null)\n",
     "  else if (settings.vram === null || settings.ram === null || settings.vram > +vram.max || settings.ram > +ram.max)\n",
     "tests.test_ui_page"),
    # CX-U3 and U4 retargeted by external reviews 6 and 7: a budget replaced since the read
    # (budgetRev, advanced by change() alone) is what keeps a late free memory from a newer budget.
    ("CX-U3 a preset's late answer applied over a newer budget", "zimage_consumer/ui/index.html",
     "  const read = budgetRev, mine = () => read === budgetRev;",
     "  const read = budgetRev, mine = () => true;", "tests.test_ui_page.PageScript"),
    ("CX-U4 a budget edit leaves a pending preset valid", "zimage_consumer/ui/index.html",
     '  if (["preset", "vram", "ram"].some((k) => k in patch)) budgetRev++;\n',
     '  if (["preset", "vram", "ram"].some((k) => k in patch) && patch.preset !== "custom") budgetRev++;\n',
     "tests.test_ui_page.PageScript"),
    ("CX-U5 the plan of the warm-up kept after it", "zimage_consumer/ui/index.html",
     "  if (previous ? previous.warming && !state.warming : !state.warming) schedulePlan();\n", "",
     "tests.test_ui_page"),
    ("CX-U6 the preview's settings in its script unescaped", "tools/ui_preview.py",
     "{script_literal(json.dumps(settings))}", "{json.dumps(json.dumps(settings))}", "tests.test_ui_page"),
    ("CX-U7 the preview's --compiled with the retired integer keys", "tools/ui_preview.py",
     "(lambda: {budget.COMPILED_GRAPH}) if compiled", "(lambda: set(range(0, 16384))) if compiled",
     "tests.test_ui_page"),
    ("CX-U8 a control's snippet in two places (PC6 as reviewed)", "tools/negative_controls.py",
     '"        return self.compiles - before\\n\\n    def warm(", "        return 0\\n\\n    def warm(",',
     '"        return self.compiles - before\\n", "        return 0\\n",', "tests.test_negative_controls"),
    # The laptop's check of the Codex fixes (2026-12-08).
    ("CX-L1 a compile with nothing to do recorded as a compile", "zimage_consumer/downloads.py",
     "        if result.get(\"already\"):\n", "        if False:\n", "tests.test_precompile"),
    # External review 5 of 3128fe4, the plan (tests/test_held_ram.py).
    # X5-P1b and X5-P1c (budget.py's cold_rss, gone with external review 6's baseline) removed.
    ("X5-P1a no runtime: its staging buffers taken as allocated", "zimage_consumer/engine.py",
     "        cache = prompts = 0\n        if self.runtime is not None:\n            try:\n"
     "                cache = int(self.runtime.engine.cache_bytes)",
     "        cache, prompts = self.machine.base_rss - self.start_rss - self.credit, 0\n        if self.runtime is not None:\n"
     "            try:\n                cache = int(self.runtime.engine.cache_bytes)", "tests.test_held_ram"),
    ("X5-P2 the group chosen without the RAM held", "zimage_consumer/engine.py",
     "                return budget.plan_group(self.inventory, machine, request.width",
     "                return budget.plan_group(self.inventory, self.machine, request.width", "tests.test_held_ram"),
    ("X5-P3 a group refused at its start ends the command", "zimage_consumer/__main__.py",
     "            if len(chunk) == 1:\n                sys.exit(f\"does not fit: {error.reason}\")\n",
     "            if True:\n                sys.exit(f\"does not fit: {error.reason}\")\n", "tests.test_held_ram"),
    # X5: 0.2.0's external review 5, the compile and the model manager (tests/test_ext5_compile.py).
    ("X5-C1 clearing the mark rewrites the record's GPU, cache and entries", "zimage_consumer/precompile.py",
     "            return _write(compile_dir, {k: v for k, v in record.items() if k != \"validated\"})\n",
     "            return write_record(compile_dir, {k: v for k, v in record.items() if k != \"validated\"})\n",
     "tests.test_ext5_compile.ClearingTheMark"),
    ("X5-C2 a compile with no graph from its image (TORCH_COMPILE_DISABLE) finished", "zimage_consumer/precompile.py",
     "    elif image_graphs != 1:\n", "    elif image_graphs > 1:\n", "tests.test_ext5_compile.NoGraphNoCompile"),
    ("X5-C3 an empty inductor cache taken for a compiled graph", "zimage_consumer/precompile.py",
     ["    elif not entries:\n",
      "isinstance(entries, list) and bool(entries) and all(",
      "    if not record[\"entries\"]:  # nothing on the disk serves a graph"],
     ["    elif False:\n",
      "isinstance(entries, list) and all(",
      "    if False:  # nothing on the disk serves a graph"],
     "tests.test_ext5_compile.NoGraphNoCompile"),
    ("X5-C4 every writer of graphs.json through one temporary file", "zimage_consumer/precompile.py",
     "        models.write_json(directory / GRAPHS, record)\n",
     "        temporary = directory / (GRAPHS + \".tmp\")\n"
     "        temporary.write_text(json.dumps(record), encoding=\"utf-8\")\n"
     "        os.replace(temporary, directory / GRAPHS)\n",
     "tests.test_ext5_compile.OneWriter"),
    ("X5-C5 the record's lock held within one process only", "zimage_consumer/precompile.py",
     "            with models.file_lock(directory / LOCK, timeout=timeout):\n",
     "            with contextlib.nullcontext():\n", "tests.test_ext5_compile.OneWriter"),
    ("X5-C6 the mark set on a record another process wrote since", "zimage_consumer/precompile.py",
     "                       if call is not None and _call_of(record) != call\n",
     "                       if False\n",
     "tests.test_ext5_compile.OneWriter"),
    ("X5-C7 the performance pack's install trusts a record read without CUDA", "zimage_consumer/__main__.py",
     "    if manager.compile_ready():\n", "    if manager.compile_state()[\"needed\"]:\n",
     "tests.test_ext5_compile.InstallThenCompile"),
    ("X5-C8 the server exits without stopping the models' task", "zimage_consumer/server.py",
     "        manager.shutdown()\n", "        pass\n", "tests.test_ext5_compile.StopTheManager"),
    ("X5-C9 the manager's shutdown leaves its running task", "zimage_consumer/downloads.py",
     "            if self.current is not None:\n                self.current.cancel.set()\n            worker = self._worker\n",
     "            worker = self._worker\n", "tests.test_ext5_compile.StopTheManager"),
    ("X5-C10 the compile only after Triton's check", "zimage_consumer/downloads.py",
     "            if task.kind != \"compile\":\n",
     "            if False:\n",
     "tests.test_ext5_compile.CompileWhenReady"),
    ("X5-C11 the compile queued twice", "zimage_consumer/downloads.py",
     "            if once:\n", "            if False:\n", "tests.test_ext5_compile.CompileWhenReady"),
    ("X5-C12 an image taken from the queue during the warm-up", "zimage_consumer/server.py",
     "            with self.gpu_lock:  # not beside a conversion, the Triton test or the measure\n",
     "            with contextlib.nullcontext():  # not beside a conversion, the Triton test or the measure\n",
     "tests.test_warmup.Server"),
    ("X5-C13 an unmatched --only selector selects nothing and passes", "tools/negative_controls.py",
     "    if unmatched:\n        raise ValueError(", "    if False:\n        raise ValueError(",
     "tests.test_ext5_compile.ControlsSelector"),
    ("X5-C14 python -m precompile runs a second copy of the module, with its own lock", "zimage_consumer/precompile.py",
     "    from zimage_consumer.precompile import main as package_main\n    sys.exit(package_main())\n",
     "    sys.exit(main())\n", "tests.test_ext5_compile.RunAsAModule"),
    # X5-U: external review 5 (Codex, 3128fe4), the page: P1-2, P2-7, P3-1. X5-U1 to U3 were
    # rewritten for review 6's one rule (canGenerate): PageScript runs the page and must see
    # each in the requests sent.
    ("X5-U1 Generate enabled by a plan of other settings", "zimage_consumer/ui/index.html",
     "  return Boolean(plan) && plan.rev === inputsRev && asking === 0 && planTimer === null && !imageMissing();\n",
     "  return Boolean(plan) && asking === 0;\n", "tests.test_ui_page.PageScript"),
    ("X5-U2 a preset's budget not waited for from its click", "zimage_consumer/ui/index.html",
     '  try { defaults = await ask("/api/defaults"); }\n', '  try { defaults = await api("/api/defaults"); }\n',
     "tests.test_ui_page.PageScript"),
    ("X5-U3 Ctrl+Enter sends what the button would not", "zimage_consumer/ui/index.html",
     "  if (!canGenerate()) return;", "  if (false) return;", "tests.test_ui_page.PageScript"),
    ("X5-U4 setup mode saves the budget at start", "zimage_consumer/ui/index.html",
     "  if (!info.setup) save();\n", "  save();\n", "tests.test_ui_page"),
    ("X5-U5 setup mode lowers a saved budget to the placeholder totals", "zimage_consumer/ui/index.html",
     "  else if (!info.setup)  // Custom (and Lightest) keep their values",
     "  else  // Custom (and Lightest) keep their values", "tests.test_ui_page"),
    ("X5-U6 the VRAM fix rounds a ceiling up", "zimage_consumer/ui/index.html",
     "  const ceiling = need < asked[which];\n", "  const ceiling = false;\n", "tests.test_ui_page"),
    # X6: 0.2.0's external review 6, the compile and the model manager, fixed as invariants
    # (tests/test_ext6_compile.py). Trusted only on positive evidence, read once (P2-2, P2-3):
    ("X6-C1 the graph's files taken from the whole cache directory", "zimage_consumer/precompile.py",
     "    return [entry for entry in cache_entries(directory) if entry.startswith(prefixes)]\n",
     "    return cache_entries(directory)\n", "tests.test_ext6_compile.Attribution tests.test_ext6_compile.Trust"),
    ("X6-C2 an image's record names every file of the directory", "zimage_consumer/precompile.py",
     "\"entries\": graph_entries(directory, keys)", "\"entries\": cache_entries(directory)", "tests.test_ext6_compile.Images"),
    ("X6-C3 cache files of another graph trusted for the record's", "zimage_consumer/precompile.py",
     "    if not _attributed(record[\"entries\"], record[\"keys\"]):\n", "    if False:\n", "tests.test_ext6_compile.Trust"),
    ("X6-C4 a record that names no GPU trusted by a process on one", "zimage_consumer/precompile.py",
     "    if record.get(\"device\") != now:\n",
     "    if record.get(\"device\") is not None and record[\"device\"] != now:\n", "tests.test_ext6_compile.Trust"),
    ("X6-C5 the warm-up's call read apart from its provenance", "zimage_consumer/precompile.py",
     "    return _call_of(load(compile_dir)[0])\n",
     "    return _call_of(read_record(compile_dir)) if load(compile_dir)[0] is not None else None\n", "tests.test_ext6_compile.OneRead"),
    ("X6-C6 an image's update reads the record twice", "zimage_consumer/engine.py",
     "        recorded = precompile._call_of(earlier)\n", "        recorded = precompile.recorded_call(self.compile_dir)\n",
     "tests.test_ext6_compile.OneRead"),
    ("X6-C7 the compiled blocks keep no cache key of their graph", "zimage_consumer/compiled.py",
     "            self.cache_keys.extend(keys)\n", "", "tests.test_ext6_compile.Attribution tests.test_ext6_compile.Images"),
    ("X6-C8 an image without keys drops a trusted record's", "zimage_consumer/engine.py",
     "            cache_keys = earlier[\"keys\"]  # no lookup of its own", "            cache_keys = []  # no lookup of its own",
     "tests.test_ext6_compile.Images"),
    # One readiness, asked after every task (P2-4):
    ("X6-C9 the compile ready without a text encoder", "zimage_consumer/downloads.py",
     "        if not self.registry.usable_kinds()[\"text\"]:\n", "        if False:\n",
     "tests.test_ext6_compile.Readiness tests.test_ext5_compile.CompileWhenReady"),
    ("X6-C10 the Models panel and the scheduler apart from the readiness", "zimage_consumer/downloads.py",
     "\"needed\": not blockers and state != \"compiled\",", "\"needed\": state != \"compiled\",", "tests.test_ext6_compile.Readiness"),
    ("X6-C11 the readiness asked after some tasks only", "zimage_consumer/downloads.py",
     "            if task.kind != \"compile\":\n",
     "            if task.kind in (\"calibrate\", \"triton\"):\n", "tests.test_ext6_compile.Readiness"),
    ("X6-C12 the command line compiles after the performance pack only", "zimage_consumer/__main__.py",
     "    if manager.compile_ready():\n", "    if performance and manager.compile_ready():\n", "tests.test_ext6_compile.Readiness"),
    # No process outlives the manager (P2-5):
    ("X6-C14 the command line's exits not through the manager's shutdown", "zimage_consumer/__main__.py",
     "        with stopped_on_exit(manager.shutdown):\n", "        with contextlib.nullcontext():\n",
     "tests.test_ext6_compile.StoppedOnExit"),
    # After the review of the fixes (docs/release-notes-0.2.0.md):
    ("X6-C20 a process that cannot tell its GPU trusts the record", "zimage_consumer/precompile.py",
     "    if now is None:\n        return None, \"this process cannot tell which GPU it compiles for\"\n"
     "    if record.get(\"device\") != now:\n",
     "    if now is not None and record.get(\"device\") != now:\n", "tests.test_ext6_compile.Trust"),
    ("X6-C21 an image whose own keys name no file keeps the record's", "zimage_consumer/engine.py",
     "        if cached and not cache_keys:\n",
     "        if cached and not precompile.graph_entries(precompile.inductor_dir(self.compile_dir), cache_keys):\n",
     "tests.test_ext6_compile.Images"),
    ("X6-C22 the readiness not asked after a task that failed", "zimage_consumer/downloads.py",
     "            if task.kind != \"compile\":\n", "            if status == \"done\" and task.kind != \"compile\":\n",
     "tests.test_ext6_compile.Readiness"),
    ("X6-C23 a failed compile queued again after another task", "zimage_consumer/downloads.py",
     "        if not state[\"needed\"] or state[\"error\"]:\n", "        if not state[\"needed\"]:\n",
     "tests.test_ext6_compile.Readiness"),
    ("X6-C24 the command line plans with another profile than the server", "zimage_consumer/__main__.py",
     "    manager = Manager(args.models, profile=args.machine)\n", "    manager = Manager(args.models)\n",
     "tests.test_ext6_compile.Readiness"),
    ("X6-C25 the command line stops at a failed install before the readiness", "zimage_consumer/__main__.py",
     "    if task.status != \"done\":\n        return f\"{task.status}: {task.error or ''}\"\n",
     "    if task.status != \"done\":\n        sys.exit(f\"{task.status}: {task.error or ''}\")\n",
     "tests.test_ext6_compile.Readiness"),
    ("X6-C26 the command line goes on after Ctrl+C", "zimage_consumer/__main__.py",
     "            print(f\"\\n{task.status}\")\n        raise\n", "            print(f\"\\n{task.status}\")\n",
     "tests.test_ext6_compile.Readiness"),
    ("X6-C27 a second signal cuts the stop short", "zimage_consumer/downloads.py",
     "                for name in (\"SIGTERM\", \"SIGHUP\", \"SIGINT\"):\n", "                for name in ():\n",
     "tests.test_ext6_compile.StoppedOnExit"),
    ("X6-C28 the server's stop dies with its terminal", "zimage_consumer/server.py",
     "            with contextlib.suppress(OSError):  # its terminal closed", "            with contextlib.nullcontext():  # its terminal closed",
     "tests.test_ext6_compile.StoppedOnExit"),
    # X6-U: external review 6 (Codex, f51aaa5), the page: P1-2, P2-1, P3-1, P3-3. Each brings
    # back a way to send what the plan on screen does not answer (or the old reason line);
    # PageScript's table of inputs (tests/page_harness.js) must see it in the requests sent.
    ("X6-U1 the same preset chosen again keeps the plan on screen", "zimage_consumer/ui/index.html",
     "  const replan = Object.keys(patch).some((k) => !UNPLANNED.includes(k) &&",
     "  const replan = Object.keys(patch).some((k) => !UNPLANNED.includes(k) && settings[k] !== patch[k] &&",
     "tests.test_ui_page.PageScript"),
    ("X6-U2 an answer for older inputs applied", "zimage_consumer/ui/index.html",
     "  if (asked !== planAsked || rev !== inputsRev) return;", "  if (asked !== planAsked) return;",
     "tests.test_ui_page.PageScript"),
    # change() decides from the keys whether a patch is planned again (external review 7 took away its
    # replan argument), so the prompt's place as an input of the plan is the list of keys left unplanned.
    ("X6-U3 the prompt is not an input of the plan", "zimage_consumer/ui/index.html",
     'const UNPLANNED = ["seed", "newSeed", "sizes"]', 'const UNPLANNED = ["seed", "newSeed", "sizes", "prompt"]',
     "tests.test_ui_page.PageScript"),
    ("X6-U4 Generate enabled while a plan of the same inputs is on its way", "zimage_consumer/ui/index.html",
     "  return Boolean(plan) && plan.rev === inputsRev && asking === 0 && planTimer === null && !imageMissing();\n",
     "  return Boolean(plan) && plan.rev === inputsRev && planTimer === null;\n", "tests.test_ui_page.PageScript"),
    ("X6-U5 Generate left disabled once the last answer is in", "zimage_consumer/ui/index.html",
     "  finally { asking--; renderEstimate(); }", "  finally { asking--; }", "tests.test_ui_page.PageScript"),
    ("X6-U6 a stale compile always blamed on PyTorch or Triton", "zimage_consumer/ui/index.html",
     '    const why = typeof k.reason === "string" && k.reason ?', "    const why = false ?",
     "tests.test_ui_page.PageScript"),
    ("X6-U7 an older read of the free memory applied after a newer one", "zimage_consumer/ui/index.html",
     '  if (["preset", "vram", "ram"].some((k) => k in patch)) budgetRev++;\n',
     '  if (["vram", "ram"].some((k) => k in patch)) budgetRev++;\n', "tests.test_ui_page.PageScript"),
    ("X6-U8 a width typed and not left sent as the one before", "zimage_consumer/ui/index.html",
     "  if (!commitFields()) return;  // a field not valid: said, and nothing sent\n", "",
     "tests.test_ui_page.PageScript"),
    ("X6-U9 an image's run-time refusal leaves the plan that fitted", "zimage_consumer/ui/index.html",
     "    // ConvRot failure, the run's own refusal): planned again.\n    schedulePlan();\n",
     "    // ConvRot failure, the run's own refusal): planned again.\n", "tests.test_ui_page.PageScript"),
    ("X6-U10 a Models task over leaves the plan of the engine before", "zimage_consumer/ui/index.html",
     "    if (modelsKey !== null && key !== modelsKey) schedulePlan();\n", "", "tests.test_ui_page.PageScript"),
    ("X6-U11 the events back after a restart with the page kept as it was", "zimage_consumer/ui/index.html",
     "  events.onopen = () => { if (lost) reloadPage(); };", "", "tests.test_ui_page.PageScript"),
    # X6-E: external review 6 (Codex, f51aaa5), the admission gate (P1-1) and the VRAM
    # evidence tool's GPU (P2-6), tests/test_held_ram.py.
    ("X6-E1 a runtime swap built on the plan made with the old runtime there", "zimage_consumer/engine.py",
     "            plan = self._admitted(requests, replacing=True)\n", "            pass\n", "tests.test_held_ram"),
    ("X6-E2 the admission made before the old runtime is closed", "zimage_consumer/engine.py",
     "        if self._shrink_cache(plan):  # closed for other weights: admitted again without it\n"
     "            plan = self._admitted(requests, replacing=True)\n",
     "        again = self._admitted(requests, replacing=True)\n"
     "        if self._shrink_cache(plan):  # closed for other weights: admitted again without it\n"
     "            plan = again\n", "tests.test_held_ram"),
    ("X6-E3 the rebuild after a swap priced as a first build", "zimage_consumer/engine.py",
     "self.machine.build_s if self.runtime is None and not replacing else", "self.machine.build_s if self.runtime is None else",
     "tests.test_held_ram.ReviewersCase"),
    ("X6-E4 the build closes a runtime of other weights itself and builds over it", "zimage_consumer/engine.py",
     "        if self.runtime is not None and weights != self.loaded:\n            raise RuntimeError(",
     "        if self.runtime is not None and weights != self.loaded:\n            self.runtime.close()\n"
     "            self.runtime = None\n        if False:\n            raise RuntimeError(",
     "tests.test_held_ram.ReviewersCase"),
    ("X6-E5 the warm-up allocates with no check", "zimage_consumer/engine.py",
     "                self._admit_warm_up(call)\n", "                pass\n", "tests.test_held_ram.WarmUpGate"),
    ("X6-E6 the warm-up's RAM not checked", "zimage_consumer/engine.py",
     "        if budget.WARM_UP_RAM + budget.RAM_MARGIN > available:\n", "        if False:\n",
     "tests.test_held_ram.WarmUpGate"),
    ("X6-E7 the evidence tool reads NVML's first GPU", "docs/evidence/ram-peak/held_check.py",
     "        return self.nvml.used(self.handle)\n", "        return self.nvml.used(self.nvml.handle(0))\n",
     "tests.test_held_ram.DeviceIdentity"),
    ("X6-E8 the evidence tool gives a verdict after a failed sample", "docs/evidence/ram-peak/held_check.py",
     "        if self.error is not None:\n            self.peak = None\n", "",
     "tests.test_held_ram.DeviceIdentity"),
    ("X6-E9 the evidence tool trusts the UUID without the PCI bus id", "docs/evidence/ram-peak/held_check.py",
     "        if tuple(self.nvml.pci(handle)) != cuda_pci:\n", "        if False:\n",
     "tests.test_held_ram.DeviceIdentity"),
    ("X6-E10 the evidence tool keeps its verdict when another program gave VRAM back",
     "docs/evidence/ram-peak/held_check.py",
     "    if device.peak is None or others is None or not baseline:\n",
     "    if device.peak is None or others is None:\n", "tests.test_held_ram.DeviceIdentity"),
    ("X6-E11 a RAM budget above what the machine has admitted as asked", "zimage_consumer/engine.py",
     "        if room < asked:\n            requests = [replace(",
     "        if False:\n            requests = [replace(", "tests.test_held_ram.Gate"),
    ("X6-E12 a half-built runtime kept for the next image", "zimage_consumer/engine.py",
     "            self.drop_runtime()  # a half-built runtime is not kept for the next image\n", "",
     "tests.test_held_ram.FailedBuild"),
    # X6-E13 (a recorded call without inputs stops the warm-up with an error) retired after
    # external review 8: the record's reader (precompile.call_problem, in load) refuses such
    # a call for every reader since external review 7, so the warm-up never gets one, and the
    # mutation changed nothing a user sees; its test caught it only through a stubbed
    # recorded_call() that the reader would refuse. tests.test_ext7_compile.Calls covers it.
    ("X6-E14 the compressed weights' decoder not prepared at the engine's start", "zimage_consumer/engine.py",
     "        self.prepare_decoders()  # nothing else runs on the GPU yet\n", "",
     "tests.test_held_ram.StartWithTheContext"),
    ("X6-E15 the RSS compared with base_rss a peak (the ext5 rule)", "zimage_consumer/engine.py",
     "        return rss - self.start_rss - self.credit - cache - prompts, rss, cache, prompts\n",
     "        return rss - (self.machine.base_rss if self.runtime is not None else self.start_rss + self.credit) "
     "- cache - prompts, rss, cache, prompts\n", "tests.test_held_ram"),
    ("X6-E16 the credit not capped at what base_rss gives a runtime", "zimage_consumer/engine.py",
     "        return max(0, self.machine.base_rss - self.start_rss)\n", "        return 2**62\n",
     "tests.test_held_ram.Credit"),
    ("X6-E17 memory that arrived between runtimes credited as reused", "zimage_consumer/engine.py",
     "            left = max(0, int(_rss_gib() * 2**30) - built[\"rss\"] - during)\n",
     "            left = max(0, int(_rss_gib() * 2**30) - self.start_rss - built[\"credit\"] - during)\n",
     "tests.test_held_ram.Credit"),
    ("X6-E18 a refusal does not say what the held RAM is", "zimage_consumer/engine.py",
     "            raise budget.Infeasible(f\"{refused.reason}; {source}\"", "            raise budget.Infeasible(f\"{refused.reason}\"",
     "tests.test_held_ram.Baseline"),
    ("X6-E19 the process's start measured after the warm-up", "zimage_consumer/engine.py",
     "        self.device_view = DeviceView()  # before anything else touches the GPU\n"
     "        self.start_rss = self._baseline_rss(cuda=True)\n",
     "        self.device_view = DeviceView()  # before anything else touches the GPU\n",
     "tests.test_held_ram.Baseline"),
    ("X6-E20 a first image that did not end credits what its runtime left", "zimage_consumer/engine.py",
     "            reused = min(left, built[\"growth\"]) if built[\"measured\"] else 0\n",
     "            reused = min(left, built[\"growth\"])\n", "tests.test_held_ram.Credit"),
    ("X6-E21 what arrived after the first image credited at the close", "zimage_consumer/engine.py",
     "            left = max(0, int(_rss_gib() * 2**30) - built[\"rss\"] - during)\n",
     "            left = max(0, int(_rss_gib() * 2**30) - built[\"rss\"])\n", "tests.test_held_ram.Credit"),
    ("X6-E22 the first image's growth not measured", "zimage_consumer/engine.py",
     "        if built is None or built[\"measured\"] or self.start_rss is None:\n",
     "        if built is None or built[\"measured\"] or self.start_rss is None or first_image:\n",
     "tests.test_held_ram.Credit"),
    ("X6-E23 ConvRot's graph loaded by a first image credited as reused", "zimage_consumer/engine.py",
     "            growth -= budget.WARM_UP_RAM\n", "            pass\n", "tests.test_held_ram.Credit"),
    ("X6-E24 a new machine profile leaves the credit above its cap", "zimage_consumer/engine.py",
     "                self.credit = min(self.credit, self._credit_cap())\n", "                pass\n",
     "tests.test_held_ram.Credit"),
    ("X6-E25 the start measured later starts CUDA in the planner's preview", "zimage_consumer/engine.py",
     "        if cuda:\n            torch.cuda.init()\n"
     "            torch.cuda.mem_get_info()  # the context exists from here, on every platform\n",
     "        if True:\n            torch.cuda.init()\n"
     "            torch.cuda.mem_get_info()  # the context exists from here, on every platform\n",
     "tests.test_held_ram.Held"),
    # X7-E: external review 7 (Codex, 6ec0384), the plan and the engine: one admission
    # (P2-2), the graph's RAM after a cancel (P2-4), the runtime's constructor (P2-5), the
    # start and the decoders (P2-6), the evidence tool's verdict (P2-10).
    # tests/test_held_ram.py.
    ("X7-E1 the page's plan made without the RAM the machine has", "zimage_consumer/engine.py",
     "        return self._admitted([request], replacing=replacing)\n",
     "        return self.plan_budgets([request], replacing=replacing)\n", "tests.test_held_ram.OneAdmission"),
    ("X7-E2 the command line's group chosen without the RAM the machine has", "zimage_consumer/engine.py",
     "        return self._admitted(requests, max_group=max_group)[\"group\"]\n",
     "        return self.plan_budgets(requests, max_group=max_group)[\"group\"]\n",
     "tests.test_held_ram.OneAdmission"),
    ("X7-E3 plan-only shows a group other than the first that runs", "zimage_consumer/__main__.py",
     "            print(budget.format_plan(engine.plan_group(requests[:groups[0]])))\n",
     "            print(budget.format_plan(engine.plan_group(requests[:size])))\n", "tests.test_held_ram.OneAdmission"),
    ("X7-E4 a cancelled first ConvRot image credits its graph", "zimage_consumer/engine.py",
     "        if first_image and built.get(\"graph\") and self._graph_loaded():\n",
     "        if first_image and built.get(\"graph\") and budget.COMPILED_GRAPH in self.compiled_keys:\n",
     "tests.test_held_ram.CancelledFirstConvRotImage"),
    ("X7-E5 a graph a cancelled image loaded taken again from the next runtime", "zimage_consumer/engine.py",
     "                          \"graph\": plan[\"profile\"][\"dit\"] == \"convrot\" and not self._graph_loaded()}",
     "                          \"graph\": plan[\"profile\"][\"dit\"] == \"convrot\" "
     "and budget.COMPILED_GRAPH not in self.compiled_keys}",
     "tests.test_held_ram.CancelledFirstConvRotImage"),
    ("X7-E6 a runtime whose constructor failed leaves its staging pinned", "zimage_consumer/runtime.py",
     "        except BaseException:\n            try:\n                self.close()\n",
     "        except BaseException:\n            try:\n                pass\n", "tests.test_held_ram.ConstructorRollback"),
    ("X7-E7 the start measured before the CUDA context on Linux", "zimage_consumer/engine.py",
     "        self.start_rss = self._baseline_rss(cuda=True)\n", "        self.start_rss = self._baseline_rss()\n",
     "tests.test_held_ram.StartWithTheContext"),
    ("X7-E8 a plan compiles the compressed weights' decoder", "zimage_consumer/engine.py",
     "                \"lossless\": self.lossless, \"allowed\": self.allowed,",
     "                \"lossless\": self.prepare_decoders(), \"allowed\": self.allowed,",
     "tests.test_held_ram.LosslessCheckedAtStart"),
    ("X7-E9 a refresh offers compressed weights whose decoder is not checked here", "zimage_consumer/engine.py",
     "        if lossless is not None and not getattr(self, \"_codec_ok\", False):\n",
     "        if False:\n", "tests.test_held_ram.LosslessCheckedAtStart"),
    ("X7-E10 the server checks a new decoder without its GPU lock", "zimage_consumer/server.py",
     "            with self.gpu_lock:\n                prepare()\n", "            if True:\n                prepare()\n",
     "tests.test_held_ram.LosslessCheckedAtStart"),
    ("X7-E11 the server does not prepare decoders installed while it runs", "zimage_consumer/server.py",
     "            self._prepare_decoders()\n            self._warm_compiled()\n", "            self._warm_compiled()\n",
     "tests.test_held_ram.LosslessCheckedAtStart"),
    ("X7-E12 the evidence tool's verdict without the GPU to itself", "docs/evidence/ram-peak/held_check.py",
     "    if not exclusive:\n        return None, None\n", "", "tests.test_held_ram.DeviceIdentity"),
    ("X7-E13 a late engine is built without the GPU lock", "zimage_consumer/server.py",
     "                    with self.gpu_lock:\n                        engine = self.make_engine()\n",
     "                    if True:\n                        engine = self.make_engine()\n",
     "tests.test_held_ram.LosslessCheckedAtStart"),
    ("X7-E14 the staging engine stays pinned when its stream fails", "zimage_consumer/streaming.py",
     "        except BaseException:\n            self.host.close()\n            raise\n",
     "        except BaseException:\n            raise\n", "tests.test_held_ram.StagingEngineRollback"),
    ("X7-E15 a runtime whose abort fails is kept", "zimage_consumer/engine.py",
     "        except BaseException:\n            self.drop_runtime()\n            raise\n        self._grow(first_image=True)\n",
     "        except BaseException:\n            raise\n        self._grow(first_image=True)\n",
     "tests.test_held_ram.AbortThatFails"),
    ("X7-E16 DF11 allowed while its decoder is held back", "zimage_consumer/engine.py",
     "                               and (k != \"lossless\" or lossless is not None)}\n", "}\n",
     "tests.test_held_ram.LosslessCheckedAtStart"),
    # X7-U: external review 7 (Codex, 6ec0384), the page. P1: what is typed is never drawn over,
    # and Generate reads and checks the fields. P2-1: every budget replaced drops a preset's read
    # on its way. P2-11: Generate waits for what can change the request, not for the comparison
    # with Fastest. PageScript sees each in the requests sent (tests/page_harness.js: the typed,
    # inputs and comparison scenarios).
    ("X7-U1 a render writes the saved width height and seed over what is typed", "zimage_consumer/ui/index.html",
     "function render() {\n  const mp",
     "function render() {\n  $(\"width\").value = settings.width; $(\"height\").value = settings.height; "
     "$(\"seed\").value = settings.seed;\n  const mp", "tests.test_ui_page.PageScript"),
    ("X7-U2 a field not valid does not stop Generate", "zimage_consumer/ui/index.html",
     "  if (!commitFields()) return;  // a field not valid: said, and nothing sent\n", "  commitFields();\n",
     "tests.test_ui_page.PageScript"),
    ("X7-U3 Use these settings leaves a preset's read on its way", "zimage_consumer/ui/index.html",
     '  if (["preset", "vram", "ram"].some((k) => k in patch)) budgetRev++;\n',
     '  if (["preset", "vram", "ram"].some((k) => k in patch) && !("prompt" in patch)) budgetRev++;\n',
     "tests.test_ui_page.PageScript"),
    ("X7-U4 a seed not valid put back to the one before when its field is left", "zimage_consumer/ui/index.html",
     "  if (value === null) { toast(FIELD_ERRORS[id]); return false; }\n",
     "  if (value === null) { toast(FIELD_ERRORS[id]); $(id).value = String(settings[id]); return false; }\n",
     "tests.test_ui_page.PageScript"),
    ("X7-U5 the new-seed box draws a seed over the one typed before it is sent", "zimage_consumer/ui/index.html",
     "  const body = request(), sent = api(\"/api/generate\", body);  // taken now, from the fields as they are\n",
     "  if (settings.newSeed) change({ seed: randomSeed() });\n  const body = request(), sent = api(\"/api/generate\", body);\n",
     "tests.test_ui_page.PageScript"),
    ("X7-U6 the controls not written by change", "zimage_consumer/ui/index.html",
     "  showControls(patch, texts);\n  save();", "  save();", "tests.test_ui_page.PageScript"),
    ("X7-U7 Generate waits for the comparison with Fastest", "zimage_consumer/ui/index.html",
     "  try { answer = await api(\"/api/plan\", { ...request(), vram_gib: best.vram, ram_gib: best.ram }); }",
     "  try { answer = await ask(\"/api/plan\", { ...request(), vram_gib: best.vram, ram_gib: best.ram }); }",
     "tests.test_ui_page.PageScript"),
    # Found by the fresh review of the fix: the page loaded again lost the fields typed and took
    # another tab's settings; a refused request with the new-seed box on lost the seed typed.
    ("X7-U8 the page loaded again without taking the fields and saving its settings", "zimage_consumer/ui/index.html",
     "addEventListener(\"pagehide\", keepTab);\n", "", "tests.test_ui_page.PageScript"),
    ("X7-U9 a refused request keeps the seed drawn over the one typed", "zimage_consumer/ui/index.html",
     "    if (next && settings.seed === next && $(\"seed\").value === next) change({ seed: body.seed });\n", "",
     "tests.test_ui_page.PageScript"),
    # X7: external review 7, the compile and the manager (tests/test_ext7_compile.py).
    ("X7-C1 the inductor's caches off in this process and the graph still trusted", "zimage_consumer/precompile.py",
     "    off = caches_off()\n    if off is not None:\n        return None,",
     "    off = None\n    if off is not None:\n        return None,", "tests.test_ext7_compile.CacheSettings"),
    ("X7-C2 the environment not read as PyTorch reads it", "zimage_consumer/precompile.py",
     "            return value != \"0\" and bool(value)\n",
     "            return value not in (\"0\", \"false\", \"\")\n", "tests.test_ext7_compile.CachesAsPyTorchReadsThem"),
    ("X7-C3 PyTorch's loaded configuration not asked", "zimage_consumer/precompile.py",
     "        config = sys.modules.get(module)\n", "        config = None\n", "tests.test_ext7_compile.CacheSettings"),
    ("X7-C4 the compiler's settings not compared with the record's", "zimage_consumer/precompile.py",
     "    if record[\"config\"] != now:\n", "    if False:\n", "tests.test_ext7_compile.CacheSettings"),
    ("X7-C5 the record written without the compiler's settings", "zimage_consumer/precompile.py",
     "            \"config\": compile_config()}\n", "            \"config\": {}}\n",
     "tests.test_ext7_compile.CacheSettings"),
    ("X7-C6 a call the warm-up cannot make trusted", "zimage_consumer/precompile.py",
     "        problem = call_problem(record[\"call\"])\n", "        problem = None\n", "tests.test_ext7_compile.Calls"),
    ("X7-C7 a call short of the block function's inputs passes", "zimage_consumer/precompile.py",
     "    if not isinstance(inputs, list) or len(inputs) != CALL_INPUTS:\n",
     "    if not isinstance(inputs, list) or not inputs:\n", "tests.test_ext7_compile.Calls"),
    ("X7-C8 a repeated install exits before the readiness", "zimage_consumer/__main__.py",
     "        print(nothing)\n        return None\n", "        sys.exit(str(nothing))\n",
     "tests.test_ext7_compile.RepeatedInstall"),
    ("X7-C9 a refused install exits before the readiness", "zimage_consumer/__main__.py",
     "        print(error)\n        return str(error)\n", "        sys.exit(str(error))\n",
     "tests.test_ext7_compile.RepeatedInstall"),
    ("X7-C10 an install with nothing to do refused as a failure", "zimage_consumer/downloads.py",
     "            raise NothingToDo(\"already installed\")\n", "            raise Refused(\"already installed\")\n",
     "tests.test_ext7_compile.RepeatedInstall"),
    ("X7-C11 the GPU read outside a process tree", "zimage_consumer/precompile.py",
     "        status, out = run_helper([\"nvidia-smi\", \"--query-gpu=index,uuid,name,compute_cap\", "
     "\"--format=csv,noheader\"],\n                                 timeout=10)\n",
     "        done = subprocess.run([\"nvidia-smi\", \"--query-gpu=index,uuid,name,compute_cap\", "
     "\"--format=csv,noheader\"],\n                              capture_output=True, text=True, timeout=10)\n"
     "        status, out = done.returncode, done.stdout\n", "tests.test_ext7_compile.Helpers"),
    ("X7-C12 another Python's pip asked outside a process tree", "zimage_consumer/triton_setup.py",
     "        return run_helper([python, \"-c\", \"import pip\"], timeout=60)[0] == 0\n",
     "        return subprocess.run([python, \"-c\", \"import pip\"], capture_output=True, timeout=60).returncode == 0\n",
     "tests.test_ext7_compile.Helpers"),
    ("X7-C13 a helper out of time left running", "zimage_consumer/downloads.py",
     "    finally:\n        tree.stop()\n        tree.process.stdout.close()\n",
     "    finally:\n        tree.process.stdout.close()\n", "tests.test_ext7_compile.Helpers"),
    ("X7-C17 another thread's cache lookup taken for the compile's", "zimage_consumer/precompile.py",
     "        if threading.get_ident() == self.thread:\n", "        if True:\n", "tests.test_ext7_compile.OtherThreads"),
    ("X7-C18 a process without caches replaces the record", "zimage_consumer/precompile.py",
     "    if caches_off() is not None:\n        return False\n    try:\n        with record_lock(compile_dir):\n",
     "    try:\n        with record_lock(compile_dir):\n", "tests.test_ext7_compile.CacheSettings"),
    ("X7-C19 a call without the inputs a block always has", "zimage_consumer/precompile.py",
     "    if any(inputs[i] is None for i in CALL_REQUIRED):\n", "    if False:\n",
     "tests.test_ext7_compile.Calls"),
    ("X7-C22 an int8 weight without its scale", "zimage_consumer/precompile.py",
     "            return \"a Linear's weight and scale do not go together\"\n", "            pass\n",
     "tests.test_ext7_compile.Calls"),
    ("X7-C23 a compiled call counted before it returns", "zimage_consumer/compiled.py",
     "            self._compile(block)\n        self.shapes[x.shape[1]]",
     "            self._compile(block)\n        self.calls += 1\n        self.shapes[x.shape[1]]",
     "tests.test_ext7_compile.GraphRan"),
    ("X7-C20 a compile without caches starts anyway", "zimage_consumer/precompile.py",
     "    off = caches_off()\n    if off is not None:\n        emit({\"done\": False,",
     "    off = None\n    if off is not None:\n        emit({\"done\": False,",
     "tests.test_ext7_compile.CacheSettings"),
    # X7-E17 on: a review of the merged fixes of external review 7 (experimental 2a56bfc). The
    # graph loaded is the inductor's return of it (``CompiledBlocks.graph_loaded``), which the
    # engine reads; the decoder's check refuses only a decoder that does not work and a GPU out
    # of memory; a plan lowered to the room says so whatever refuses it.
    ("X7-E17 the graph taken as loaded before the inductor returns it", "zimage_consumer/compiled.py",
     "                compiled = compile_fx(graph, example_inputs)\n            self.cache_keys.extend(keys)\n"
     "            self.graph_loaded = True\n",
     "                self.graph_loaded = True\n                compiled = compile_fx(graph, example_inputs)\n"
     "            self.cache_keys.extend(keys)\n", "tests.test_ext7_compile.GraphRan"),
    ("X7-E18 the graph's load not said", "zimage_consumer/compiled.py",
     "            self.graph_loaded = True\n            return compiled\n", "            return compiled\n",
     "tests.test_ext7_compile.GraphRan"),
    ("X7-E19 the engine reads the graph from the calls that returned", "zimage_consumer/engine.py",
     "getattr(self.blocks, \"graph_loaded\", False) is True\n", "getattr(self.blocks, \"calls\", 0) > 0\n",
     "tests.test_held_ram.CancelledFirstConvRotImage"),
    ("X7-E20 every error of the decoder's check a refusal", "zimage_consumer/engine.py",
     "                self.lossless_refused = f\"their decoder's check failed ({error_line(error)})\"\n"
     "                raise\n",
     "                self.lossless_refused = f\"their decoder's check failed ({error_line(error)})\"\n"
     "                return self.lossless\n", "tests.test_held_ram.LosslessCheckedAtStart"),
    ("X7-E21 the driver's out of memory at the decoder's check raised", "zimage_consumer/engine.py",
     " or \"out of memory\" in str(e).lower() for e in chain):\n", " for e in chain):\n",
     "tests.test_held_ram.LosslessCheckedAtStart"),
    ("X7-E22 the decoder's failed check raised without a reason", "zimage_consumer/engine.py",
     "                self.lossless_refused = f\"their decoder's check failed ({error_line(error)})\"\n",
     "", "tests.test_held_ram.LosslessCheckedAtStart"),
    ("X7-E23 the RAM lowered said only when the RAM refuses", "zimage_consumer/engine.py",
     "            if room >= asked or not {\"ram_GiB\", \"vram_GiB\"} & set(refused.needs):\n",
     "            if room >= asked or \"ram_GiB\" not in refused.needs:\n",
     "tests.test_held_ram.OneAdmission"),
    ("X7-E24 a CUDA error wrapped by the decoder's compile taken for a decoder that does not work",
     "zimage_consumer/engine.py",
     "    if any(not isinstance(e, CodecUnavailable) and str(e).startswith(\"CUDA error\") for e in chain):\n",
     "    if False:\n", "tests.test_held_ram.LosslessCheckedAtStart"),
    ("X7-E25 an earlier refusal of the decoder kept at a refresh", "zimage_consumer/engine.py",
     "        if pending is not None:  # checked again (prepare_decoders): an earlier refusal no longer stands\n"
     "            self.lossless_refused = None\n", "",
     "tests.test_held_ram.LosslessCheckedAtStart"),
    ("X7-E26 every refusal after the RAM was lowered said as the RAM's", "zimage_consumer/engine.py",
     "            if room >= asked or not {\"ram_GiB\", \"vram_GiB\"} & set(refused.needs):\n",
     "            if room >= asked:\n", "tests.test_held_ram.OneAdmission"),
    # X7-U10..: external review 7, round 2 (the fresh review of experimental 2a56bfc), the page.
    # P2-A: a budget the user did not get by clicking Fastest or Balanced carried their label, so
    # the next load read the free memory and raised it. P2-B: a reload stopped at the first field
    # not valid and lost the valid ones typed after it. PageScript: the inputs ("reloaded"),
    # failures and reload scenarios, in the requests sent.
    ("X7-U10 Use these settings labels Fastest's budget Fastest", "zimage_consumer/ui/index.html",
     "    ram: r.ram_gib, newSeed: false, preset: \"custom\" });",
     "    ram: r.ram_gib, newSeed: false, preset: r.vram_gib === info.defaults.vram_gib "
     "&& r.ram_gib === info.defaults.ram_gib ? \"fastest\" : \"custom\" });", "tests.test_ui_page.PageScript"),
    ("X7-U11 a failed read labels the budget by the preset it equals", "zimage_consumer/ui/index.html",
     "    if (mine()) { change({ preset: \"custom\" });",
     "    if (mine()) { change({ preset: [\"balanced\", \"fastest\"].find((n) => presetBudget(n).vram === settings.vram "
     "&& presetBudget(n).ram === settings.ram) || \"custom\" });", "tests.test_ui_page.PageScript"),
    ("X7-U12 a reload stops at the first field not valid", "zimage_consumer/ui/index.html",
     "  for (const id of FIELDS) if (fieldValue(id) !== null) commitField(id);\n",
     "  for (const id of FIELDS) { if (fieldValue(id) === null) break; commitField(id); }\n",
     "tests.test_ui_page.PageScript"),
    ("X7-U13 a field not valid not kept over a reload", "zimage_consumer/ui/index.html",
     "  for (const id of FIELDS) if (fieldValue(id) === null) texts[id] = $(id).value;\n",
     "", "tests.test_ui_page.PageScript"),
    # Found by the fresh review of round 2: every tab loads again on the same event, so another
    # tab's save could land before this tab's new page read the settings; a write the browser
    # refused threw out of change() before the new revision, and the old plan sent the new prompt.
    ("X7-U14 a reload takes the settings another tab saved", "zimage_consumer/ui/index.html",
     "const stored = isObject(fromTab.settings) ? fromTab.settings : readObject(shared, \"zic.settings\");",
     "const stored = readObject(shared, \"zic.settings\");", "tests.test_ui_page.PageScript"),
    ("X7-U15 a write the browser refuses throws out of change", "zimage_consumer/ui/index.html",
     "  try { if (text === null) store().removeItem(key); else store().setItem(key, text); }\n"
     "  catch (error) { if (text !== null) writeStore(store, key, null); }  // nor is an older value: it would come back\n",
     "  if (text === null) store().removeItem(key); else store().setItem(key, text);\n", "tests.test_ui_page.PageScript"),
    # Found by the second fresh review of round 2: the fields were taken as the reload started,
    # so what was typed while it was on its way was lost, and an F5 took the settings every tab
    # saves. They are taken as the page is left (pagehide).
    ("X7-U16 the page kept as its reload starts not as it is left", "zimage_consumer/ui/index.html",
     "addEventListener(\"pagehide\", keepTab);\n"
     "// A tab hidden may be discarded or killed without a pagehide (Chrome's Memory Saver, a phone),\n"
     "// and loaded again when it is shown: what is typed is kept as it is hidden too.\n"
     "document.addEventListener(\"visibilitychange\", () => { if (document.visibilityState === \"hidden\") keepTab(); });\n"
     "// The page loads again (the engine started, or the events came back: the server may have\n"
     "// restarted); keepTab() keeps this tab's settings and fields as it is left.\n"
     "function reloadPage() { location.reload(); }",
     "function reloadPage() { keepTab(); location.reload(); }", "tests.test_ui_page.PageScript"),
    # Found by the third fresh review of round 2: a tab discarded while hidden (Chrome's Memory
    # Saver, a phone) is loaded again with no pagehide, and lost the fields typed.
    ("X7-U17 a tab discarded while hidden loses the fields typed", "zimage_consumer/ui/index.html",
     "document.addEventListener(\"visibilitychange\", () => { if (document.visibilityState === \"hidden\") keepTab(); });\n",
     "", "tests.test_ui_page.PageScript"),
    # X8-E: external review 8 (Codex, 916168a). P2-4: the record's reader is total over JSON
    # values (an error while checking the call is a malformed record). P2-9: the release
    # matrix's VRAM verdict names the allocator, and its summaries point to the physical one.
    ("X8-E1 an error while checking the record's call raised to its reader", "zimage_consumer/precompile.py",
     "    except Exception as error:\n        return f\"the record is malformed (",
     "    except ZeroDivisionError as error:\n        return f\"the record is malformed (",
     "tests.test_ext7_compile.Calls"),
    ("X8-E3 the allocator's VRAM verdict named as the device's", "tools/release_perf_check.py",
     "\"within_vram_allocator\": peak <= vram * 2**30,", "\"within_vram\": peak <= vram * 2**30,",
     "tests.test_ext7_compile.AllocatorVerdict"),
    ("X8-E4 the RAM matrix's summary without the physical verdict's source", "tools/release_perf_check.py",
     "               \"all_within_vram_allocator\": all(r[\"within_vram_allocator\"] for r in made),\n"
     "               \"vram_physical\": PHYSICAL,\n",
     "               \"all_within_vram_allocator\": all(r[\"within_vram_allocator\"] for r in made),\n",
     "tests.test_ext7_compile.AllocatorVerdict"),
    # External review 8 (P2-1): a budget slider moved while /api/info was on its way was replaced
    # by start(), and the page sent Balanced's budget under Custom. Each slider on its own.
    ("X8-U1 the RAM slider moved before the page started is replaced", "zimage_consumer/ui/index.html",
     "<input type=\"range\" id=\"ram\" step=\"0.5\" disabled>", "<input type=\"range\" id=\"ram\" step=\"0.5\">",
     "tests.test_ui_page.PageScript"),
    ("X8-U2 the VRAM slider moved before the page started is replaced", "zimage_consumer/ui/index.html",
     "<input type=\"range\" id=\"vram\" step=\"0.1\" disabled>", "<input type=\"range\" id=\"vram\" step=\"0.1\">",
     "tests.test_ui_page.PageScript"),
    # External review 8 (P2-2): an answer's save() while the tab was hidden wrote this tab's copy
    # with the settings alone, over the texts keepTab() had kept: two writers of the copy.
    ("X8-U3 an answer saved while the tab is hidden drops the texts kept", "zimage_consumer/ui/index.html",
     ["  const texts = {};\n"
      "  for (const id of FIELDS) if (fieldValue(id) === null) texts[id] = $(id).value;\n"
      "  writeStore(shared, \"zic.settings\", JSON.stringify(settings));\n"
      "  writeStore(tab, TAB, JSON.stringify({ settings, texts }));\n",
      "  for (const id of FIELDS) if (fieldValue(id) !== null) commitField(id);\n  save();\n}"],
     ["  writeStore(shared, \"zic.settings\", JSON.stringify(settings));\n"
      "  writeStore(tab, TAB, JSON.stringify({ settings }));\n",
      "  const texts = {};\n"
      "  for (const id of FIELDS) if (fieldValue(id) === null) texts[id] = $(id).value; else commitField(id);\n"
      "  save();\n"
      "  writeStore(tab, TAB, JSON.stringify({ settings, texts }));\n}"],
     "tests.test_ui_page.PageScript"),
    # Image to image (0.3, docs/img2img.md)
    ("I2I-1 the encode in the decoder's layout (needs a GPU)", "zimage_consumer/decode.py",
     "    layout = torch.channels_last\n", "", "tests.test_img2img"),
    ("I2I-2 an input image the server lost is ignored", "zimage_consumer/server.py",
     "None if key is None else self.image(key)", "self.images.get(key)", "tests.test_input_images"),
    ("I2I-3 the step cache planned for fewer steps", "zimage_consumer/budget.py",
     "                       and img2img_steps is None else [])", "                       else [])", "tests.test_img2img"),
    ("I2I-4 several images from an image as a group", "zimage_consumer/engine.py",
     "        if len(requests) > 1 and any(request.from_image for request in requests):\n", "        if False:\n",
     "tests.test_img2img"),
    ("I2I-5 the input image's encode not in the plan", "zimage_consumer/budget.py",
     "    if image_encode is not None:", "    if False:", "tests.test_img2img"),
    ("I2I-6 a change to ConvRot's weights charged to one image", "zimage_consumer/budget.py",
     "SWITCH_SHARE = 0.25\n", "SWITCH_SHARE = 1\n", "tests.test_img2img"),
    ("P3-1 the FP8 text encoder beside ConvRot at a discount", "zimage_consumer/budget.py",
     "    if profile[\"dit\"] == profile[\"text\"] == \"fp8\":\n        weights = LOSS[\"fp8\"]",
     "    if profile[\"dit\"] in LOSSY_WEIGHTS and profile[\"text\"] == \"fp8\":\n        weights = LOSS[\"fp8\"]",
     "tests.test_performance_profiles"),
    ("P3-2 FP8 in both, dominated by ConvRot, still a candidate", "zimage_consumer/budget.py",
     "    best = min(_without_dominated(candidates), key=", "    best = min(candidates, key=",
     "tests.test_performance_profiles"),
    ("I2I-7 an image of another size taken for the one encoded", "zimage_consumer/engine.py",
     "(self._digest(), self.width, self.height) if", "self._digest() if", "tests.test_img2img"),
    ("I2I-8 the encoded image kept without a limit", "zimage_consumer/runtime.py",
     "        while len(self.memory) > self.ENTRIES:\n            self.memory.popitem(last=False)\n", "",
     "tests.test_img2img"),
    ("I2I-9 the encoded images' bytes not counted", "zimage_consumer/budget.py",
     "        held = own + (0 if new else images_held)\n", "        held = own\n",
     "tests.test_img2img"),
    ("I2I-10 a new runtime planned with the old one's encoded image", "zimage_consumer/budget.py",
     "image_encoded and not switch)", "image_encoded)", "tests.test_img2img"),
    # The resident blocks arrive during the first step (docs/img2img.md), for text to image too.
    ("I2I-11 a resident block waits for a streaming slot", "zimage_consumer/streaming.py",
     "        return unit not in self.residents or bool(unit.decodes)\n", "        return True\n", "tests.test_img2img"),
    ("I2I-12 a compressed resident keeps the slot it was decoded from", "zimage_consumer/streaming.py",
     "                if own is not None and slot is not None:\n", "                if False:\n", "tests.test_img2img"),
    ("I2I-13 a resident block waited for at every step", "zimage_consumer/runtime.py",
     "                current[\"arriving\"].discard(unit)\n", "", "tests.test_img2img"),
    ("I2I-14 the resident blocks' loads not in the plan", "zimage_consumer/budget.py",
     "(\"resident\", kind) if first else", "\"resident\" if first else", "tests.test_img2img"),
    # The external review of 0.3.0 (c488584).
    ("I2I-15 a new runtime charged with the old one's encoded images", "zimage_consumer/budget.py",
     'own + (0 if new else images_held)',
     'own + images_held', "tests.test_img2img"),
    ("I2I-16 the image before stays while another is on its way", "zimage_consumer/ui/index.html",
     'change({ task: "image", image: null, madeFrom',
     'change({ task: "image", madeFrom', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-17 an older upload's answer taken", "zimage_consumer/ui/index.html",
     '    if (rev !== imageRev) return;\n    change({ image,',
     '    change({ image,', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-18 the start's check removes an image just chosen", "zimage_consumer/ui/index.html",
     '.ok || rev !== imageRev) return;',
     '.ok) return;', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-19 an image removed comes back with its upload", "zimage_consumer/ui/index.html",
     '  if ("image" in patch) { imageRev++;',
     '  if (patch.image) { imageRev++;', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-20 the size typed while an image loads is lost", "zimage_consumer/ui/index.html",
     '...(settings.madeFrom || sizeTyped() !== size ? {}',
     '...(settings.madeFrom ? {}', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-21 a new start held to the settings before it by the next image", "zimage_consumer/ui/index.html",
     'madeFrom: source.file || settings.madeFrom === sourceMet ? null : settings.madeFrom });',
     'madeFrom: settings.madeFrom });', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-22 the page does not say what the settings started from", "zimage_consumer/ui/index.html",
     '           ...(fromImage() && settings.madeFrom ? { made_from: settings.madeFrom } : {}) };',
     '         };', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-23 the image's button offered for any refusal", "zimage_consumer/ui/index.html",
     '    if (otherSource && settings.madeFrom) {',
     '    if (settings.madeFrom) {', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-24 a result's settings accepted with another image", "zimage_consumer/server.py",
     '        if made_from is not None:\n',
     '        if False:\n', "tests.test_input_images"),
    ("I2I-25 an input image beyond the RAM of the image being made", "zimage_consumer/server.py",
     'job.room is not None and need <= job.room',
     'job.room is not None', "tests.test_input_images"),
    ("I2I-26 an input image let in before the plan", "zimage_consumer/server.py",
     'job is None or job.room is not None and need <= job.room',
     'job is None or job.room is None or need <= job.room', "tests.test_input_images"),
    ("I2I-27 two input images read at once", "zimage_consumer/server.py",
     'lambda: not self.input_busy and (allowed() or not wait))',
     'lambda: allowed() or not wait)', "tests.test_input_images"),
    ("I2I-28 an image planned while an input image is read", "zimage_consumer/server.py",
     '                    self._after_inputs()\n',
     '', "tests.test_input_images"),
    ("I2I-29 a retry planned while an input image is read", "zimage_consumer/server.py",
     '                    self.changed.wait_for(lambda: not self.input_busy)\n',
     '', "tests.test_input_images"),
    ("I2I-30 the RAM an input image keeps not taken from the room", "zimage_consumer/server.py",
     '                    self.current.room -= kept\n',
     '                    pass\n', "tests.test_input_images"),
    ("I2I-31 the input images held not taken from the room", "zimage_consumer/server.py",
     '0 if plan["memory"].get("held_MiB") else self._inputs_held()',
     '0', "tests.test_input_images"),
    ("I2I-32 a JSON body of any size", "zimage_consumer/server.py",
     '        if not 0 <= length <= MAX_JSON:\n',
     '        if length < 0:\n', "tests.test_input_images"),
    ("I2I-33 a file of any size", "zimage_consumer/server.py",
     '        if not 0 < length <= MAX_FILE:\n',
     '        if length <= 0:\n', "tests.test_input_images"),
    ("I2I-34 a job over keeps its input image", "zimage_consumer/server.py",
     '        self.status, self.source, self.request = status, None, self.request.released()\n',
     '        self.status = status\n', "tests.test_input_images"),
    ("I2I-35 any format Pillow reads", "zimage_consumer/img2img.py",
     'Image.open(file, formats=FORMATS)',
     'Image.open(file)', "tests.test_img2img"),
    ("I2I-36 a picture of any size decoded", "zimage_consumer/img2img.py",
     '    if pixels > MAX_PIXELS:\n',
     '    if False:\n', "tests.test_img2img"),
    ("I2I-37 the pixels read without asking for their RAM", "zimage_consumer/img2img.py",
     '    with room(header + need, kept_bytes(size)):\n',
     '    with nullcontext():\n', "tests.test_img2img"),
    ("I2I-38 a progressive JPEG's coefficients not counted", "zimage_consumer/img2img.py",
     '    elif image.info.get("progressive"):',
     '    elif False:', "tests.test_img2img"),
    ("I2I-39 16 bits a pixel clipped to white", "zimage_consumer/img2img.py",
     '    if image.mode.startswith("I"):',
     '    if False:', "tests.test_img2img"),
    ("I2I-40 the proposed size beyond the longest side", "zimage_consumer/img2img.py",
     '    scale = min(scale, most / max(width, height))\n',
     '', "tests.test_img2img"),
    ("I2I-41 the proposed size beyond a megapixel", "zimage_consumer/img2img.py",
     'if size[0] * size[1] <= pixels] or [min(sizes)]',
     '] or [min(sizes)]', "tests.test_img2img"),
    ("I2I-42 the caller's image used as it changes", "zimage_consumer/engine.py",
     '            request = replace(request, image=request.image.copy()).check()\n',
     '            pass\n', "tests.test_img2img"),
    ("I2I-43 a result keeps its input image", "zimage_consumer/engine.py",
     '        return Result(request=request.released(), image=image,',
     '        return Result(request=request, image=image,', "tests.test_img2img"),
    ("I2I-44 a digest written by the sender", "zimage_consumer/engine.py",
     ' if name in data and name != "image_sha256"}',
     ' if name in data}', "tests.test_img2img"),
    ("I2I-45 a strength that runs no step", "zimage_consumer/engine.py",
     '        if self.from_image and self.steps < 1:\n',
     '        if False:\n', "tests.test_img2img"),
    ("I2I-46 a cancel not seen after the last step", "zimage_consumer/engine.py",
     '            if cancel is not None and cancel():  # after the last step too',
     '            if step + 1 < steps and cancel is not None and cancel():  # after the last step too', "tests.test_img2img"),
    ("I2I-47 the VAE's limit without what is live beside it", "zimage_consumer/budget.py",
     'VAE_LIVE = 16 * MiB',
     'VAE_LIVE = 0', "tests.test_img2img"),
    ("I2I-48 the runtime's own limit for the VAE", "zimage_consumer/runtime.py",
     '        return min(budget.vae_limit(self.allocator_cap, weights, tensor.nbytes, images),\n',
     '        return min(self.allocator_cap,\n', "tests.test_img2img"),
    ("I2I-49 a compressed resident planned without a slot", "zimage_consumer/budget.py",
     '                if decode or not own:\n',
     '                if not own:\n', "tests.test_img2img"),
    ("I2I-50 FP8 dropped for a ConvRot of another decode", "zimage_consumer/budget.py",
     'convrot.get(rest(r), math.inf)]',
     'min(convrot.values(), default=math.inf)]', "tests.test_performance_profiles.Dominance"),
    ("I2I-51 the text tab sends the image tab's image", "zimage_consumer/ui/index.html",
     '...(fromImage() ? { image:',
     '...(settings.image ? { image:', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-52 the image tab with no image makes a text to image", "zimage_consumer/ui/index.html",
     'const imageMissing = () => fromImage() && !settings.image;',
     'const imageMissing = () => false;', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-53 the text tab waits for the image tab's upload", "zimage_consumer/ui/index.html",
     ' && planTimer === null && !imageMissing();',
     ' && planTimer === null && !imageAsked && !imageMissing();', "tests.test_ui_page.PageScript.test_the_tabs"),
    ("I2I-54 a tab changed keeps the plan of the other", "zimage_consumer/ui/index.html",
     'const replan = Object.keys(patch)',
     'const replan = !patch.task && Object.keys(patch)', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-55 one size for every tab", "zimage_consumer/ui/index.html",
     'back = settings.sizes[patch.task], [width',
     'back = null, [width', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-56 a size typed and not left lost with a change of tab", "zimage_consumer/ui/index.html",
     'const left = [$("width").value, $("height").value], back',
     'const left = [String(settings.width), String(settings.height)], back', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-57 the image's size put in the text tab", "zimage_consumer/ui/index.html",
     ': fromImage() ? { width, height } :',
     ': true ? { width, height } :', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-58 an image that arrives plans the text tab again", "zimage_consumer/ui/index.html",
     '(fromImage() || !IMAGE_ONLY.includes(k))',
     'true', "tests.test_ui_page.PageScript.test_the_tabs"),
    ("I2I-59 an image saved before the tabs left in the text tab", "zimage_consumer/ui/index.html",
     'settings.task = settings.image ? "image" : "text";',
     'settings.task = "text";', "tests.test_ui_page.PageScript.test_the_tabs"),
    ("I2I-60 an image dropped in the text tab stays unseen", "zimage_consumer/ui/index.html",
     'change({ task: "image", image: null, madeFrom',
     'change({ image: null, madeFrom', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-61 a text result's settings put in the image tab", "zimage_consumer/ui/index.html",
     '                       : { task: "text" }),',
     '                       : {}),', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-62 the image held to settings whose image was there", "zimage_consumer/ui/index.html",
     '  if (fromImage()) sourceMet = madeFrom;',
     '  if (false) sourceMet = madeFrom;', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    # The external review of 034d0bb.
    ("I2I-63 the start's check knows an image by its id alone", "zimage_consumer/ui/index.html",
     '  const rev = imageRev;\n  if (!settings.image || (await fetch(`/api/image/${settings.image}`)).ok || rev !== imageRev) return;',
     '  const image = settings.image;\n  if (!image || (await fetch(`/api/image/${image}`)).ok || settings.image !== image) return;', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-64 a file too large leaves the image before", "zimage_consumer/ui/index.html",
     'async function chooseImage(source) {\n',
     'async function chooseImage(source) {\n  if (source.size > MAX_FILE) { toast("The image\'s file must be of 64 MB at most."); return; }\n', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-65 a size not valid lost with a change of tab", "zimage_consumer/ui/index.html",
     '    if (back && !("width" in patch)) texts = { width, height };\n',
     '', "tests.test_ui_page.PageScript.test_generate_waits_for_the_input_image_chosen_last"),
    ("I2I-66 the text tab waits for the image tab's plan", "zimage_consumer/ui/index.html",
     '  if (planAsked) planAsked.abort();',
     '', "tests.test_ui_page.PageScript.test_the_tabs"),
    ("I2I-67 an image before comes back from a full storage", "zimage_consumer/ui/index.html",
     'if (text !== null) writeStore(store, key, null); }',
     '}', "tests.test_ui_page.PageScript.test_the_tabs"),
    ("I2I-68 an image kept with its file's decoder", "zimage_consumer/img2img.py",
     '    flat = Image.new("RGB", image.size, "white")\n',
     '    if image.mode == "RGB" and not image.has_transparency_data:\n        return image\n    flat = Image.new("RGB", image.size, "white")\n', "tests.test_img2img"),
    ("I2I-69 transparency after the picture is resized", "zimage_consumer/img2img.py",
     '        made = _flat(image)\n',
     '        made = _flat(image.resize(size, Image.Resampling.LANCZOS))\n', "tests.test_img2img"),
    ("I2I-70 a transparent grey of 16 bits left as it is", "zimage_consumer/img2img.py",
     '        if key is not None:\n',
     '        if False:\n', "tests.test_img2img"),
    ("I2I-71 a WebP's decoder opened before its RAM is asked for", "zimage_consumer/img2img.py",
     '    if full is not None:\n        pixels',
     '    if False:\n        pixels', "tests.test_img2img"),
    ("I2I-72 an input image counted after the next is let in", "zimage_consumer/server.py",
     'entry = img2img.open_image(source, self.input_memory, lambda pixels: keep(InputImage(pixels)))',
     'entry = keep(InputImage(img2img.open_image(source, self.input_memory)))', "tests.test_input_images"),
    ("I2I-78 the RAM freed stays in the process", "zimage_consumer/server.py",
     '            trim_heap()  # what was freed',
     '            pass  # what was freed', "tests.test_input_images"),
    ("I2I-73 the check of a source waits for the image being made", "zimage_consumer/server.py",
     '(allowed() or not wait)',
     'allowed()', "tests.test_input_images"),
    ("I2I-74 a check given up not said to the next image", "zimage_consumer/server.py",
     '                self.changed.notify_all()  # it no longer waits',
     '                pass  # it no longer waits', "tests.test_input_images"),
    ("I2I-75 the decode of a group planned as one image's", "zimage_consumer/budget.py",
     'max(0, images - 1) * (8 * tensors',
     '0 * (8 * tensors', "tests.test_img2img"),
    ("I2I-76 the decode of a group run as one image's", "zimage_consumer/runtime.py",
     '        images = self.group["images"] if self.group is not None else 1\n        return min(',
     '        images = 1\n        return min(', "tests.test_img2img"),
    ("I2I-77 a change of weights in the exact mode planned as none", "zimage_consumer/budget.py",
     '            switch = loaded is not None and',
     '            switch = mode == "performance" and loaded is not None and', "tests.test_img2img"),
]
# X6, the process trees: each platform's own code, caught there (tests.test_ext6_compile.ProcessTrees runs on
# both). The README counts both platforms' lists (tests/test_negative_controls.py).
ONLY = {"nt": [
    # The tool resumed but not put in the job: skipping _enter_job left it suspended, and
    # the tests waiting for it hung the whole run (6 hours on the laptop, external review 6).
    ("X6-C18 the tool not put in its Job Object", "zimage_consumer/downloads.py",
     "        return bool(ctypes.windll.kernel32.AssignProcessToJobObject(wintypes.HANDLE(job), handle))\n",
     "        return True\n", "tests.test_ext6_compile.ProcessTrees"),
    ("X6-C29 the job's end not waited for", "zimage_consumer/downloads.py",
     "            while not _job_empty(self.job) and time.monotonic() < deadline:\n", "            while False:\n",
     "tests.test_ext6_compile.ProcessTrees"),
    # POSIX: the guard ends what a tool that exited left (process_guard.py); Windows: _run's stop only.
    ("X6-C13 a task's tree stopped only when it is cancelled or late", "zimage_consumer/downloads.py",
     "            tree.stop()\n            reader.join(timeout=5)",
     "            if task.cancel.is_set() or deadline is not None and time.monotonic() > deadline:\n"
     "                tree.stop()\n            reader.join(timeout=5)", "tests.test_ext6_compile.ProcessTrees"),
], "posix": [
    ("X6-C15 a tool that exited taken for all it started", "zimage_consumer/process_guard.py",
     "    _end_all(child, grace)\n", "    if child.poll() is None:\n        _end_all(child, grace)\n",
     "tests.test_ext6_compile.ProcessTrees"),
    ("X6-C16 the grace period watches the tool not the others", "zimage_consumer/process_guard.py",
     "        while _others(child) and time.monotonic() < deadline:\n",
     "        while child.poll() is None and time.monotonic() < deadline:\n", "tests.test_ext6_compile.ProcessTrees"),
    ("X6-C17 SIGTERM and SIGHUP not routed to the shutdown", "zimage_consumer/downloads.py",
     "            for name in (\"SIGTERM\", \"SIGHUP\"):\n                number",
     "            for name in ():\n                number",
     "tests.test_ext6_compile.StoppedOnExit tests.test_ext6_compile.ServerStoppedBySigterm"),
    ("X6-C19 the group's guard blind to its parent's death", "zimage_consumer/process_guard.py",
     "    while child.poll() is None and not stopping and os.getppid() == parent:\n",
     "    while child.poll() is None and not stopping:\n", "tests.test_ext6_compile.ServerKilled"),
    ("X6-C30 the guard dies of its group's SIGTERM", "zimage_consumer/process_guard.py",
     "    signal.signal(signal.SIGTERM, lambda number, frame: stopping.append(number))\n", "",
     "tests.test_ext6_compile.ProcessTrees"),
    ("X6-C31 a daemon that left the group outlives the guard", "zimage_consumer/process_guard.py",
     "    _subreaper()\n", "", "tests.test_ext6_compile.ProcessTrees"),
    # X7: the guard without /proc (tests.test_ext7_compile.GuardWithoutProc hides it on Linux).
    ("X7-C14 the guard drains only while its tool runs", "zimage_consumer/process_guard.py",
     "        others = _others(child)\n        if others is None:",
     "        others = _others(child) if child.poll() is None else set()\n        if others is None:",
     "tests.test_ext7_compile.GuardWithoutProc"),
    ("X7-C15 the guard without /proc cannot list the processes", "zimage_consumer/process_guard.py",
     "        listing = subprocess.Popen([\"ps\"", "        return None\n        listing = subprocess.Popen([\"ps\"",
     "tests.test_ext7_compile.GuardWithoutProc"),
    ("X7-C21 the guard trusts a /proc it cannot read", "zimage_consumer/process_guard.py",
     "        if os.getpid() in table:\n            return table\n", "        return table\n",
     "tests.test_ext7_compile.GuardWithoutProc"),
    ("X7-C16 the guard waits for its own ps", "zimage_consumer/process_guard.py",
     "        if pid != listing.pid:", "        if True:", "tests.test_ext7_compile.GuardWithoutProc"),
    # External review 8, P2-8: a /proc that cannot be listed is no table, and ps is tried.
    ("X8-E2 a /proc that cannot be listed stops the guard before ps", "zimage_consumer/process_guard.py",
     "    except OSError:\n        names = []\n", "    except ZeroDivisionError:\n        names = []\n",
     "tests.test_ext7_compile.GuardWithoutProc"),
]}
MUTATIONS += ONLY["nt" if os.name == "nt" else "posix"]
if os.name == "nt":  # SO_REUSEADDR lets a second server share a port only on Windows
    MUTATIONS.append(("R5 SO_REUSEADDR on Windows: two servers on one port", "zimage_consumer/server.py",
                      "    allow_reuse_address = os.name != \"nt\"\n", "    allow_reuse_address = True\n",
                      "tests.test_requests"))


CONTROL_LIMIT = 1800  # seconds for a control's modules; the whole suite has SUITE_LIMIT
SUITE_LIMIT = 3600


def run(copy, tests, limit=CONTROL_LIMIT):
    """``python -m unittest TESTS`` in the copy: its exit status (None when it was still
    running after ``limit`` seconds) and the last line of its stderr. When it ends, however
    it ends, what it started is ended: on Windows every process of it (a Job Object,
    ``downloads.ProcessTree`` of the tree as it is, not of the copy); on POSIX its process
    group (SIGKILL to the session it leads), which does not reach a descendant that started
    a session of its own (``setsid``: a daemon), nor one that moved to another group. Its
    output goes to files: a control that left a process behind, or hung, held the pipe this
    read and stopped the whole run (X6-C18 left its tool suspended: 6 hours on the laptop,
    external review 6)."""
    command = [PY, "-m", "unittest", *tests.split()]
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        if os.name == "nt":
            sys.path.insert(0, str(ROOT))
            try:
                from zimage_consumer.downloads import ProcessTree
            finally:
                sys.path.remove(str(ROOT))
            tree = ProcessTree(command, cwd=copy, stdout=out, stderr=err)
            process, stop = tree.process, tree.stop
        else:
            import signal
            process = subprocess.Popen(command, cwd=copy, stdout=out, stderr=err, start_new_session=True)

            def stop():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
                process.wait()
        try:
            status = process.wait(limit)
        except subprocess.TimeoutExpired:
            status = None
        finally:
            stop()
        err.seek(0)
        lines = err.read().decode("utf-8", "replace").strip().splitlines()
    if status is None:
        return None, f"HUNG: still running after {limit} s"
    return status, (lines or ["?"])[-1]


def link(target, link_path):
    if os.name == "nt":  # a junction needs no privilege
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link_path), str(target)], check=True, capture_output=True)
    else:
        link_path.symlink_to(target, target_is_directory=True)


def unlink(link_path):
    if os.name == "nt":
        os.rmdir(link_path)  # removes the junction, not what it points to
    else:
        link_path.unlink()


def selected(argv):
    """The controls ``argv`` asks for: all of them, or with ``--only NAME ...`` (names or
    prefixes, also comma-separated, up to the next option) those whose name starts with
    one. ValueError when ``--only`` selects nothing, or one of its names matches no
    control: an unmatched one printed "0/0 regressions caught" and exited 0, so a group
    left out of a release check passed unseen (0.2.0's external review 5)."""
    if "--only" not in argv:
        return list(MUTATIONS)
    names = []
    for arg in argv[argv.index("--only") + 1:]:
        if arg.startswith("--"):
            break
        names += [name for name in arg.split(",") if name]
    if not names:
        raise ValueError("--only needs at least one control name or prefix")
    unmatched = [name for name in names if not any(m[0].startswith(name) for m in MUTATIONS)]
    if unmatched:
        raise ValueError(f"--only: no control starts with {', '.join(unmatched)}")
    return [m for m in MUTATIONS if m[0].startswith(tuple(names))]


def main():
    weights = "--no-weights" not in sys.argv[1:]
    try:  # before anything runs
        mutations = selected(sys.argv[1:])
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    copy = Path(tempfile.mkdtemp(prefix="zic-negative-"))
    try:
        # The VRAM evidence tool too: tests/test_held_ram.py tests it (X6-E7 to E9).
        for name in ("zimage_consumer", "tools", "tests", "benchmarks", "docs/evidence/ram-peak"):
            shutil.copytree(ROOT / name, copy / name, ignore=shutil.ignore_patterns("__pycache__"))
        (copy / "logs").mkdir()
        for name in ("laptop-calibrated3.json",) if weights else ():
            if (ROOT / "logs" / name).exists():
                shutil.copy(ROOT / "logs" / name, copy / "logs" / name)
        if weights and (ROOT / "models").is_dir():
            link(ROOT / "models", copy / "models")
        missed = 0
        for name, file, old, new, tests in mutations:
            path = copy / file
            original = path.read_text(encoding="utf-8")
            olds, news = ([old], [new]) if isinstance(old, str) else (old, new)
            if any(original.count(o) != 1 for o in olds):
                print(f"SNIPPET NOT FOUND: {name} in {file}")
                missed += 1
                continue
            mutated = original
            for o, n in zip(olds, news):
                mutated = mutated.replace(o, n)
            path.write_text(mutated, encoding="utf-8", newline="")
            try:
                status, last = run(copy, tests)
            finally:
                path.write_text(original, encoding="utf-8", newline="")
            caught = status not in (0, None)  # a hang is a broken control, not a catch
            missed += not caught
            verdict = "caught" if caught else "NOT CAUGHT" if status == 0 else "HUNG"
            print(f"{verdict}: {name} -> {tests}: {last}", flush=True)
        status, last = run(copy, "discover -s tests", SUITE_LIMIT)
        print(f"restored, whole suite: {last}")
        print(f"{len(mutations) - missed}/{len(mutations)} regressions caught")
        return 1 if missed or status != 0 else 0  # None: the suite hung
    finally:
        if (copy / "models").exists():
            unlink(copy / "models")
        shutil.rmtree(copy, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
