"""Image to image (docs/img2img.md): the input image, the strength, the plan and, with a GPU,
the planned VAE encode against diffusers' encoder. The server's side: test_input_images.py."""

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import replace
import io
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest import mock

from PIL import Image
import torch

from zimage_consumer import budget, img2img
from zimage_consumer.engine import Cancelled, Engine, Request, pixels_sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402

GOOD = {"prompt": "a cat", "width": 256, "height": 256, "seed": 1, "vram_gib": 5.5, "ram_gib": 12.0, "mode": "exact"}


def picture(size=(256, 256), mode="RGB"):
    return Image.effect_noise(size, 60).convert(mode)


def file_of(image, kind, **options):
    file = io.BytesIO()
    image.save(file, kind, **options)
    return file


# A picture opened in a process of its own: the RAM asked for its pixels, and the RSS's peak.
MEASURE = """
import sys, tempfile, threading, time
import psutil
from PIL import Image
from contextlib import nullcontext
from zimage_consumer import img2img
size, kind, options = eval(sys.argv[1])
def file(size):
    made = tempfile.TemporaryFile()
    kept = {k: v for k, v in options.items() if k not in ("turned", "mode")}
    if options.get("turned"):
        kept["exif"] = Image.Exif()
        kept["exif"][274] = 6
    Image.effect_noise((size[0] // 8, size[1] // 8), 60).resize(size).convert(options.get("mode", "RGB")).save(made, kind, **kept)
    return made
img2img.open_image(file((256, 256)))  # the decoder's library
source, asked, process = file(size), [], psutil.Process()
base, peak, over = process.memory_info().rss, [0], threading.Event()
def watch():
    while not over.is_set():
        peak[0] = max(peak[0], process.memory_info().rss)
        time.sleep(0.0005)
thread = threading.Thread(target=watch)
thread.start()
image = img2img.open_image(source, lambda need, keeps=0: asked.append(need) or nullcontext())
over.set()
thread.join()
print(asked[1], peak[0] - base)
"""


def request(**change):
    return Request(**{**GOOD, "image": picture(), **change})


class Input(unittest.TestCase):
    def test_the_steps_are_those_of_diffusers(self):
        from diffusers import FlowMatchEulerDiscreteScheduler, ZImageImg2ImgPipeline
        from types import SimpleNamespace
        scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
        scheduler.set_timesteps(8)
        pipe = SimpleNamespace(scheduler=scheduler)
        for strength in [k / 100 for k in range(1, 101)] + [k / 8 for k in range(1, 9)]:
            timesteps, steps = ZImageImg2ImgPipeline.get_timesteps(pipe, 8, strength, "cpu")
            self.assertEqual(img2img.steps_of(strength, 8), steps, strength)
            self.assertEqual(len(timesteps), steps, strength)
        self.assertEqual([img2img.steps_of(k / 8, 8) for k in range(1, 9)], list(range(1, 9)))

    def test_prepare_crops_the_center_and_keeps_an_image_already_right(self):
        image = picture((256, 256))
        self.assertEqual(img2img.prepare(image, 256, 256).tobytes(), image.tobytes())
        wide = Image.new("RGB", (900, 300), "red")
        wide.paste("blue", (300, 0, 600, 300))
        made = img2img.prepare(wide, 256, 256)
        self.assertEqual((made.size, made.crop((8, 0, 248, 256)).getcolors()), ((256, 256), [(240 * 256, (0, 0, 255))]))

    def test_prepare_puts_transparency_over_white(self):
        self.assertEqual(img2img.prepare(Image.new("RGBA", (64, 64), (0, 0, 0, 0)), 64, 64).getpixel((0, 0)),
                         (255, 255, 255))

    def test_the_proposed_size_is_one_the_pipeline_accepts(self):
        for size in ((1024, 1024), (4000, 3000), (3000, 4000), (640, 480), (50, 50), (9000, 300), (1000, 1000)):
            width, height = img2img.fit_size(*size)
            Request(**{**GOOD, "width": width, "height": height}).check()
        self.assertEqual(img2img.fit_size(4000, 3000), (1168, 880))
        self.assertEqual(img2img.fit_size(640, 480), (640, 480))

    def test_the_proposed_size_keeps_the_proportions_and_the_megapixel(self):
        # External review of 0.3.0, P2-6: 4000x600 gave 2048x400, 5024x3008 gave 1328x800.
        self.assertEqual(img2img.fit_size(4000, 600), (2048, 304))
        self.assertEqual(img2img.fit_size(600, 4000), (304, 2048))
        for width in range(300, 9000, 347):
            for height in range(300, 9000, 413):
                w, h = img2img.fit_size(width, height)
                with self.subTest(size=(width, height), proposed=(w, h)):
                    self.assertTrue(w % 16 == h % 16 == 0 and 256 <= min(w, h) and max(w, h) <= 2048)
                    self.assertLessEqual(w * h, 1024 * 1024)
                    if max(width / height, height / width) <= 8:  # what the two limits allow
                        # the crop: at most half a step of the grid on each side
                        kept = min(w / h * height / width, width / height * h / w)
                        self.assertGreater(kept, 1 - 16 / min(w, h))

    def test_what_is_not_an_image_is_a_value_error(self):
        with self.assertRaises(ValueError):
            img2img.open_image(io.BytesIO(b"not an image"))
        whole = file_of(picture(), "PNG").getvalue()
        with self.assertRaises(ValueError):
            img2img.open_image(io.BytesIO(whole[:len(whole) // 2]))

    def test_only_the_formats_named(self):
        for kind in ("JPEG", "PNG", "WEBP", "BMP", "GIF"):
            made = img2img.open_image(file_of(picture((64, 48)), kind))
            self.assertEqual((made.mode, made.size), ("RGB", (64, 48)), kind)
        for kind in ("TIFF", "PPM", "ICO"):
            with self.assertRaises(ValueError, msg=kind):
                img2img.open_image(file_of(picture((64, 48)), kind))

    def test_upright_and_16_bits(self):
        turned = Image.Exif()
        turned[274] = 6
        self.assertEqual(img2img.open_image(file_of(picture((64, 48)), "JPEG", exif=turned)).size, (48, 64))
        grey = img2img.open_image(file_of(Image.new("I;16", (8, 8), 0x4000), "PNG"))
        self.assertEqual(grey.getpixel((0, 0)), (64, 64, 64))  # Pillow's own conversion: white

    def test_a_large_picture_is_reduced_and_a_huge_one_refused_unread(self):
        asked = []

        def room(need, keeps=0):
            asked.append((need, keeps))
            return nullcontext()
        made = img2img.open_image(file_of(Image.new("RGB", (4000, 3000), "red"), "PNG"), room)
        self.assertEqual(made.size, (3344, 2508))
        self.assertLessEqual(made.width * made.height, img2img.KEPT_PIXELS)
        self.assertEqual(asked[1][1], 4 * 3344 * 2508)
        # 48 megapixels: a JPEG's decoder reads it at half the size
        made = img2img.open_image(file_of(Image.new("L", (8000, 6000)), "JPEG"), room)
        self.assertEqual((made.size, asked[3][0] < 128 << 20), ((3344, 2508), True))
        asked.clear()
        with self.assertRaisesRegex(ValueError, "60 megapixels"):
            img2img.open_image(file_of(Image.new("1", (10000, 6000)), "PNG"), room)
        self.assertEqual(len(asked), 1)  # the header only

    def test_it_takes_no_more_ram_than_it_asked_for(self):
        # External review of 0.3.0, P1-2: what the server lets in beside an image being made.
        for name, size, kind, options in (
                ("a photo turned", (4000, 3000), "JPEG", {"turned": True}), ("a screenshot", (4000, 3000), "PNG", {}),
                ("transparent", (2500, 2000), "PNG", {"mode": "RGBA"}), ("WebP", (3000, 2000), "WEBP", {}),
                ("progressive", (8000, 6000), "JPEG", {"progressive": True}),
                ("progressive, 4:4:4", (3000, 2000), "JPEG", {"progressive": True, "subsampling": 0})):
            with self.subTest(name):
                done = subprocess.run([sys.executable, "-c", MEASURE, repr((size, kind, options))], capture_output=True,
                                      text=True, timeout=300, cwd=Path(__file__).resolve().parents[1])
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                asked, taken = map(int, done.stdout.split())
                self.assertLess(taken, asked + (8 << 20))


class Requests(unittest.TestCase):
    def test_checked(self):
        self.assertEqual(request(strength=0.5).check().steps, 4)
        self.assertEqual(Request(**GOOD).check().steps, 8)
        for change in ({"strength": 0}, {"strength": 1.1}, {"strength": float("nan")}, {"strength": "0.5"},
                       {"strength": True}, {"strength": 1e-18}, {"image": picture((128, 256))}, {"image": picture(mode="L")},
                       {"image": "a path"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                request(**change).check()

    def test_the_metadata_has_the_hash_not_the_image(self):
        data = request(strength=0.5).public()
        self.assertNotIn("image", data)
        self.assertEqual((data["strength"], len(data["image_sha256"])), (0.5, 64))
        self.assertEqual(Request(**GOOD).public(), GOOD)

    def test_a_result_keeps_the_digest_not_the_pixels(self):
        made = request(strength=0.5).check()
        kept = made.released()
        self.assertIsNone(kept.image)
        self.assertEqual((kept.public(), kept.image_key(), kept.steps), (made.public(), made.image_key(), 4))
        # What a request says of itself is not the sender's to write.
        self.assertIsNone(Request.from_dict({**GOOD, "image_sha256": "0" * 64}).image_sha256)

    def test_the_callers_image_changed_meanwhile_changes_nothing(self):
        # External review of 0.3.0, P2-3: the PNG said what the caller's image had become. And
        # the encoded image is kept under the digest: other pixels would be under it.
        mine = request()
        before, pixels = pixels_sha256(mine.image), mine.image.tobytes()
        engine = Engine.__new__(Engine)
        engine.lock, engine.busy, ran = threading.RLock(), False, []

        def generate(asked, progress, cancel):
            mine.image.paste("red", (0, 0, 256, 256))
            ran.append((asked.image.tobytes(), asked.image_key()[0]))
            return asked.released()
        engine._generate = generate
        result = engine.generate(mine)
        self.assertEqual(ran, [(pixels, before)])
        self.assertEqual(result.public()["image_sha256"], before)
        with self.assertRaises(ValueError):
            engine.generate(result)  # its pixels are gone

    def test_a_cancel_is_seen_after_the_only_step_too(self):
        # External review of 0.3.0, P3: at strength 0.125 nothing ever asked for it.
        for strength, stops_at in ((0.125, [1]), (0.25, [1]), (1, [1])):
            engine, events = Engine.__new__(Engine), []
            engine._cancelled = lambda runtime: events.append("stopped")
            runtime = mock.MagicMock()

            def pipe(callback_on_step_end, **options):
                for step in range(img2img.steps_of(strength, 8)):
                    callback_on_step_end(pipe, step, 0, {})
                self.fail("decoded")
            pipe.text_encoder = pipe.transformer = mock.Mock()
            runtime.img2img_pipeline = pipe
            engine.runtime, engine._build = runtime, lambda requests, progress: ({}, mock.Mock(), 0.0)
            with mock.patch("zimage_consumer.engine.generator"), self.assertRaises(Cancelled):
                engine._generate(request(strength=strength).check(), events.append, lambda: True)
            self.assertEqual([e["step"] for e in events[:-1]], stops_at)
            self.assertEqual(events[-1], "stopped")

    def test_the_result_is_without_the_pixels(self):
        engine, runtime = Engine.__new__(Engine), mock.MagicMock()
        engine.encoded, engine.prompt_cache, engine._grow = OrderedDict(), (16, None), lambda **options: None
        runtime.img2img_pipeline.return_value.images = [picture()]
        plan = {"profile": {"dit": "bf16"}, "exact": True}
        engine.runtime, engine._build = runtime, lambda requests, progress: (plan, mock.Mock(), 0.0)
        asked = request().check()
        with mock.patch.multiple("zimage_consumer.engine", generator=mock.DEFAULT, _memory_report=mock.DEFAULT), \
                mock.patch.object(torch.cuda, "synchronize"):
            result = engine._generate(asked, lambda event: None, None)
        self.assertIs(runtime.img2img_pipeline.call_args.kwargs["image"], asked.image)
        self.assertIsNone(result.request.image)
        self.assertEqual(result.request.public(), asked.public())

    def test_one_image_at_a_time(self):
        engine = Engine.__new__(Engine)
        asked = []
        engine._admitted = lambda requests, **options: asked.append((len(requests), options))
        self.assertEqual(engine.group_size([request(), request(seed=2)]), 1)
        self.assertEqual(asked, [(1, {})])
        with self.assertRaises(ValueError):
            engine._same_kind([request(), request(seed=2)])


class Plan(unittest.TestCase):
    def plan(self, steps, size=1024, ram=12.0, **options):
        return budget.plan(synthetic.inventory(), synthetic.laptop(), size, size, 5.5, ram, img2img_steps=steps,
                           **options)

    def test_fewer_steps_take_less_and_the_encode_is_counted(self):
        text, two, eight = self.plan(None), self.plan(2), self.plan(8)
        self.assertLess(two["seconds"]["denoise"], eight["seconds"]["denoise"] / 3)
        self.assertEqual(eight["seconds"]["denoise"], text["seconds"]["denoise"])
        self.assertGreater(eight["seconds"]["encode"], text["seconds"]["encode"])
        self.assertTrue(two["exact"])

    def test_no_step_cache(self):
        options = {"mode": "performance", "convrot": synthetic.convrot()}
        self.assertTrue(any(a.get("step_cache") for a in self.plan(None, **options)["alternatives"]))
        self.assertFalse(any(a.get("step_cache") for a in self.plan(5, **options)["alternatives"]))

    def test_after_an_exact_image_the_performance_mode_moves_to_convrot_and_stays(self):
        options = {"mode": "performance", "convrot": synthetic.convrot(), "compiled": budget.compile_keys(1024, 1024)}
        exact, fast = ({"dit": dit, "text": "bf16"} for dit in ("bf16", "convrot"))
        for steps in (4, 5, 6, 7, 8):
            moved, after = (self.plan(steps, loaded=loaded, **options) for loaded in (exact, fast))
            self.assertEqual([moved["profile"]["dit"], after["profile"]["dit"]], ["convrot", "convrot"], steps)
            # the time shown counts the whole change; only the choice spreads it
            self.assertGreaterEqual(moved["seconds"]["total"], after["seconds"]["total"] + synthetic.laptop().rebuild_s)


    def test_an_image_encoded_before_costs_no_time_and_no_encoder_memory(self):
        kept, new = self.plan(4, image_encoded=True), self.plan(4)
        text = self.plan(None)
        self.assertLess(kept["seconds"]["encode"], new["seconds"]["encode"])
        self.assertEqual(kept["seconds"]["encode"], text["seconds"]["encode"])
        self.assertEqual(kept["memory"]["decode_host_MiB"], text["memory"]["decode_host_MiB"])
        # a runtime built again for other weights has encoded nothing
        options = {"mode": "performance", "convrot": synthetic.convrot(), "allowed": {"dit": {"convrot"}, "text": {"bf16"}},
                   "loaded": {"dit": "bf16", "text": "bf16"}}
        moved, never = (self.plan(4, image_encoded=value, **options)["seconds"]["encode"] for value in (True, False))
        self.assertEqual(moved, never)


    def test_the_images_held_go_with_their_runtime(self):
        # External review of 0.3.0, P2-4: after four inputs in performance mode, an exact image
        # was refused for the RAM of a cache its own runtime would not have.
        entry = budget.encoded_image_bytes(1024, 1024)
        held = 400 * budget.MiB
        def peak(steps=4, **options):
            result = self.plan(steps, images_held=held, ram=64.0, **options)
            return result["memory"]["ram_peak_MiB"] - result["layout"]["ram_cache_MiB"], result["profile"]["dit"]
        bf16 = {"dit": "bf16", "text": "bf16"}
        (stays, _), (fresh, _), (encoded, _), (text, _) = (
            peak(loaded=bf16), peak(first_image=True), peak(loaded=bf16, image_encoded=True), peak(None, loaded=bf16))
        self.assertAlmostEqual(stays - fresh, held // budget.MiB, delta=1)
        self.assertAlmostEqual(stays - encoded, entry / budget.MiB, delta=1)  # its own is among those held
        none = self.plan(None, loaded=bf16, ram=64.0)
        self.assertAlmostEqual(text - none["memory"]["ram_peak_MiB"] + none["layout"]["ram_cache_MiB"], 400, delta=1)
        # A change of weights builds another runtime too.
        convrot = {"mode": "performance", "convrot": synthetic.convrot(),
                   "allowed": {"dit": {"convrot"}, "text": {"bf16"}}}
        (moved, _), (there, _) = (peak(loaded={"dit": dit, "text": "bf16"}, **convrot) for dit in ("bf16", "convrot"))
        self.assertAlmostEqual(there - moved, held // budget.MiB, delta=1)


class Placement(unittest.TestCase):
    """The planner and the runtime give the VAE the same VRAM, so what the planner says stays
    in VRAM does (external review of 0.3.0, P2-1: 2.5 MiB of prompt, live only in the
    runtime, sent 849 MiB of a planned encode to host RAM)."""

    SIZE = 2032, 1712

    def test_one_limit_for_the_plan_and_the_run(self):
        from zimage_consumer.runtime import ConsumerRuntime
        inventory, machine, (width, height) = synthetic.inventory(), synthetic.laptop(), self.SIZE
        runtime = ConsumerRuntime.__new__(ConsumerRuntime)
        hosts, vae = set(), budget._meta_vae(inventory.vae_config)
        pixels = torch.empty(1, 3, height, width, dtype=torch.bfloat16, device="meta")
        latents = torch.empty(1, 16, height // 8, width // 8, dtype=torch.bfloat16, device="meta")
        for vram in (3.9, 4.0, 4.01, 4.02, 4.03, 4.1, 5.5):  # both sides of where the encode fits
            runtime.allocator_cap = budget.allocator_cap(vram, machine.context_bytes)
            planned = {}

            def note(kind, plan):
                def noted(*args):
                    planned[kind] = args[-1]
                    return plan(*args)
                return noted
            with mock.patch.object(budget, "_encode_plan", note("encode", budget._encode_plan)), \
                    mock.patch.object(budget, "_decode_plan", note("decode", budget._decode_plan)):
                result = budget.evaluate(inventory, machine, width, height, vram, 0, 0, caption_tokens=512, img2img_steps=6)
            for kind, weights, tensor in (("encode", budget.module_bytes(vae.encoder), pixels),
                                          ("decode", inventory.vae.device_bytes, latents)):
                for live in (0, 5 << 19, budget.VAE_LIVE):  # 2.5 MiB: 512 tokens
                    with mock.patch.object(torch.cuda, "memory_allocated", return_value=weights + tensor.nbytes + live):
                        self.assertEqual(runtime._vae_limit(weights, tensor) // budget.MiB, planned[kind], (vram, kind, live))
                with mock.patch.object(torch.cuda, "memory_allocated", return_value=runtime.allocator_cap - budget.MiB):
                    self.assertEqual(runtime._vae_limit(weights, tensor), budget.MiB)  # never more than is free
            hosts.add(budget.decode_host_bytes(budget._encode_plan(inventory.vae_config, width, height, planned["encode"])) > 0)
            self.assertGreaterEqual(result["memory"]["decode_host_MiB"] * budget.MiB + budget.MiB, budget.decode_host_bytes(
                budget._encode_plan(inventory.vae_config, width, height, planned["encode"])))
        self.assertEqual(hosts, {True, False})

    def test_the_runtime_places_with_that_limit(self):
        from zimage_consumer import runtime as module
        made = module.ConsumerRuntime.__new__(module.ConsumerRuntime)
        made.engine, made.vae, made.vae_encoder_unit, made.vae_unit = (mock.MagicMock() for _ in range(4))
        made.vae_unit.device_bytes, made.allocator_cap, made.cap_fraction, made.plans = 100 << 20, 2000 << 20, 1.0, []
        made.planned_encode, made.planned_decode = mock.MagicMock(), mock.MagicMock()
        made.planned_encode.report.return_value = made.planned_decode.report.return_value = {}
        made._empty_cache = lambda: None
        tensor = torch.empty(1, 16, 8, 8, dtype=torch.bfloat16)
        with mock.patch.object(budget, "module_bytes", return_value=100 << 20), \
                mock.patch.object(torch.cuda, "memory_allocated", return_value=101 << 20):
            made._encode_image(tensor)
            made.decode_exact(tensor, {})
        limit = budget.vae_limit(2000 << 20, 100 << 20, tensor.nbytes)
        self.assertLess(limit, (2000 - 101) << 20)
        made.planned_encode.assert_called_once_with(tensor, limit)
        made.planned_decode.assert_called_once_with(tensor, limit)


class EncodedImages(unittest.TestCase):
    """The encoder's output kept per input image (runtime.ImageCache)."""

    def runtime(self):
        from zimage_consumer.runtime import ConsumerRuntime, ImageCache
        runtime = ConsumerRuntime.__new__(ConsumerRuntime)
        runtime.image_cache, runtime.image_key, runtime.plans, runtime.encoded = ImageCache(), None, [], 0

        def encode(pixels):
            runtime.encoded += 1
            return torch.cat([pixels, -pixels], dim=1)
        runtime._encode_image = encode
        return runtime

    def test_the_same_tensor_comes_back_and_another_image_is_encoded(self):
        runtime = self.runtime()
        one, two = (torch.rand(1, 3, 8, 8).to(memory_format=torch.channels_last) for _ in range(2))
        with runtime.input_image("one"):
            first = runtime.encode_exact(one)
        with runtime.input_image("one"):
            again = runtime.encode_exact(one)
        self.assertEqual(runtime.encoded, 1)
        self.assertTrue(torch.equal(first, again))
        self.assertEqual(first.stride(), again.stride())
        with runtime.input_image("two"):
            self.assertTrue(torch.equal(runtime.encode_exact(two), torch.cat([two, -two], dim=1)))
        runtime.encode_exact(one)  # outside an image with a key nothing is kept or reused
        self.assertEqual((runtime.encoded, len(runtime.image_cache.memory)), (3, 2))

    def test_only_the_last_few_are_kept_and_their_bytes_counted(self):
        runtime = self.runtime()
        kept = runtime.image_cache
        for key in range(kept.ENTRIES + 2):
            with runtime.input_image(key):
                runtime.encode_exact(torch.rand(1, 3, 8, 8))
            with runtime.input_image(0):  # used: stays
                runtime.encode_exact(torch.rand(1, 3, 8, 8))
        self.assertEqual(sorted(kept.memory), [0, 3, 4, 5])
        self.assertEqual(kept.nbytes, kept.ENTRIES * 2 * 3 * 64 * 4)

    def test_the_key_is_the_pixels_and_the_size(self):
        image = picture((256, 512))
        turned = Image.frombytes("RGB", (512, 256), image.tobytes())
        self.assertEqual(request(height=512, image=image).image_key(), request(height=512, image=image.copy(), seed=9,
                                                                               strength=0.25).image_key())
        self.assertNotEqual(request(height=512, image=image).image_key(), request(width=512, image=turned).image_key())
        self.assertIsNone(Request(**GOOD).image_key())

    def test_the_engine_plans_with_it_and_counts_its_bytes(self):
        from zimage_consumer.runtime import ImageCache
        engine = Engine.__new__(Engine)
        engine.prompt_cache, engine.encoded, engine.cached_now, engine.loaded = (16, None), {}, set(), {}
        engine.fp8 = engine.lossless = engine.convrot = None
        engine.caption_tokens = lambda prompt: 32
        engine.runtime = type("Runtime", (), {"image_cache": ImageCache()})()
        asked = request()
        entry = budget.encoded_image_bytes(256, 256)
        options = engine._plan_options([asked], False)
        self.assertEqual((options["image_encoded"], options["images_held"]), (False, 0))
        engine.runtime.image_cache.put(asked.image_key(), torch.zeros(1, 32, 32, 32, dtype=torch.bfloat16))
        self.assertTrue(engine._plan_options([asked], False)["image_encoded"])
        self.assertFalse(engine._plan_options([asked], True)["image_encoded"])  # a new runtime has none
        self.assertFalse(engine._plan_options([request(image=picture())], False)["image_encoded"])
        self.assertEqual((engine._images_bytes(), engine._plan_options([asked], False)["images_held"]), (entry, entry))
        # a request without its pixels, as a plan has it: the same image, or none seen yet
        self.assertTrue(engine._plan_options([asked.check().released()], False)["image_encoded"])
        unseen = replace(asked, image=None, image_sha256="")
        self.assertEqual(engine._plan_options([unseen], False)["img2img_steps"], 6)
        self.assertFalse(engine._plan_options([unseen], False)["image_encoded"])


class ResidentsArrive(unittest.TestCase):
    """The blocks that stay in VRAM are loaded during the first step, beside the computation,
    for text to image too (streaming.StreamPhase.residents)."""

    def setUp(self):
        from contextlib import nullcontext
        from zimage_consumer import streaming
        self.copies = copies = []

        class Slot:
            def __init__(self, nbytes):
                self.buffer, self.free_event = object(), None

        def copy_unit(unit, host, device, packed=None):
            copies.append((unit.name, device, packed))
        for patch in (mock.patch.object(streaming, "Slot", Slot), mock.patch.object(streaming, "copy_unit", copy_unit),
                      mock.patch.object(torch.cuda, "Event", mock.Mock),
                      mock.patch.object(torch.cuda, "stream", lambda stream: nullcontext()),
                      mock.patch.object(torch.cuda, "current_stream", mock.Mock()),
                      mock.patch.object(torch.cuda, "synchronize", lambda: None)):
            patch.start()
            self.addCleanup(patch.stop)
        self.phase = streaming.StreamPhase

    def units(self, count, decodes=()):
        made = [mock.Mock(decodes=list(decodes), device_bytes=16, slot_bytes=24, weight_bytes=16) for _ in range(count)]
        for index, unit in enumerate(made):
            unit.name = f"dit.layers.{index}"
        return made

    def start(self, units, residents, slots=1):
        engine = mock.Mock(lock=threading.Lock())
        engine.fetch = lambda unit: (None, None)
        engine.stats = mock.Mock(h2d_bytes=0, units_streamed=0, wait_seconds=0.0)
        stream = self.phase(engine, [u for u in units if u not in residents], slots, residents=residents)
        self.addCleanup(stream.close)
        return stream

    def loaded(self, stream, count):
        with stream.condition:
            self.assertTrue(stream.condition.wait_for(lambda: len(self.copies) >= count and stream.inflight is None, 5))
        return [name for name, _, _ in self.copies]

    def test_a_resident_waits_for_no_slot_and_keeps_its_buffer(self):
        one, two, three, four = units = self.units(4)
        stream = self.start(units, residents=[one, three])
        own = stream.residents[one].buffer, stream.residents[three].buffer
        stream.extend(units)
        self.assertEqual(self.loaded(stream, 3), [u.name for u in (one, two, three)])  # two holds the one slot
        self.assertEqual(stream.arrive(one), own[0])
        stream.acquire(two)
        self.assertEqual(stream.arrive(three), own[1])
        stream.release(two)
        self.loaded(stream, 4)
        stream.acquire(four)
        self.assertEqual([device for _, device, _ in self.copies],
                         [own[0], stream.slots[0].buffer, own[1], stream.slots[0].buffer])
        with self.assertRaises(RuntimeError):  # it arrives once
            stream.arrive(one)

    def test_a_compressed_resident_is_decoded_from_a_slot_and_gives_it_back(self):
        one, two, three = units = self.units(3, decodes=["a tensor"])
        stream = self.start(units, residents=[one, two])
        stream.extend(units)
        self.loaded(stream, 3)
        slot = stream.slots[0].buffer
        self.assertEqual([(device, packed) for _, device, packed in self.copies],
                         [(stream.residents[one].buffer, slot), (stream.residents[two].buffer, slot), (slot, None)])

    def test_the_blocks_hook_waits_for_it_once(self):
        from zimage_consumer.runtime import ConsumerRuntime
        runtime = ConsumerRuntime.__new__(ConsumerRuntime)
        unit = self.units(1)[0]
        unit.module, unit.quantized = torch.nn.Identity(), False
        current = {"resident": {unit}, "arriving": {unit}, "resident_buffers": {}, "step": 0, "stream": mock.Mock()}
        runtime._hook(unit, lambda: current)
        for _ in range(3):  # three steps
            unit.module(torch.zeros(1))
        current["stream"].arrive.assert_called_once_with(unit)
        unit.bind.assert_called_once_with(current["stream"].arrive.return_value)
        current["stream"].acquire.assert_not_called()

    def test_the_first_step_is_planned_with_the_loads(self):
        machine = replace(synthetic.laptop(), disk_Bps=0.5e9)  # no computation hides these reads
        result = budget.plan(synthetic.inventory(), machine, 512, 512, 5.5, 6.0, first_image=True)
        self.assertGreater(result["layout"]["resident_blocks"], 4)
        size = sum(u.host_bytes for u in synthetic.inventory().dit)
        self.assertGreater(result["seconds"]["first_step"], 0.95 * size / machine.disk_Bps)

    def test_the_first_step_hides_the_loads(self):
        machine = synthetic.laptop()
        size = int(0.05 * machine.disk_Bps)  # read in half a block's computation
        blocks = [(("resident", "disk") if index % 2 else "disk", size, 0.1) for index in range(10)]
        here = [("resident" if index % 2 else "disk", size, 0.1) for index in range(10)]
        arriving, before = (budget.simulate(units, 1, machine)[-1] for units in (blocks, here))
        self.assertLess(arriving, before + 0.1)  # loaded first, the five took 0.25 s

    def test_a_compressed_resident_is_planned_with_the_slot_it_is_decoded_from(self):
        # External review of 0.3.0, P2-5: with one slot it waits for the block before it.
        machine = replace(synthetic.laptop(), h2d_Bps=1e9, decode_contention=0.0)

        def end(slots, decode, after=False):
            units = [("cache", 10**8, 1.0, False, 0.05), (("resident", "cache"), 10**8, 1.0, False, decode)]
            return budget.simulate(units + units[:1] * after, slots, machine)[-1]
        self.assertAlmostEqual(end(2, 0.05), 2.15)  # copied and decoded beside the first block
        self.assertAlmostEqual(end(1, 0.05), 2.30)  # only once the first block has run
        self.assertAlmostEqual(end(1, 0.0), 2.15)  # as it is, into its own buffer: no slot
        self.assertAlmostEqual(end(1, 0.05, after=True), 3.30)  # the slot given back at once

    def test_more_vram_is_never_planned_slower(self):
        for mode in ("exact", "performance"):
            for steps in (None, 4, 6):
                options = {"mode": mode, "img2img_steps": steps}
                if mode == "performance":
                    options.update(convrot=synthetic.convrot(), loaded={"dit": "convrot", "text": "bf16"},
                                   compiled=budget.compile_keys(1024, 1024))
                for ram in (8.0, 16.0):
                    seconds = [budget.plan(synthetic.inventory(), synthetic.laptop(), 1024, 1024, vram, ram,
                                           **options)["seconds"]["total"] for vram in (3.5, 4.0, 4.5, 5.0, 5.5)]
                    for index, value in enumerate(seconds):
                        self.assertLess(value, min(seconds[:index + 1]) + 0.3, (mode, steps, ram, seconds))


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class Encode(unittest.TestCase):
    def test_the_planned_encode_is_the_encoders_bit_for_bit_at_any_limit(self):
        from diffusers import AutoencoderKL
        from diffusers.image_processor import VaeImageProcessor
        from zimage_consumer.decode import PlannedEncode
        torch.manual_seed(0)
        blocks = 4
        vae = AutoencoderKL(down_block_types=("DownEncoderBlock2D",) * blocks, up_block_types=("UpDecoderBlock2D",) * blocks,
                            block_out_channels=(32, 64, 64, 64), layers_per_block=2, latent_channels=16,
                            use_quant_conv=False, use_post_quant_conv=False)
        encoder = vae.encoder.to("cuda", torch.bfloat16).eval()
        pixels = VaeImageProcessor(vae_scale_factor=16).preprocess(picture((1280, 1024))).to("cuda", torch.bfloat16)
        with torch.inference_mode():
            expected = encoder(pixels)
            hosts = []
            for limit in (4096, 220, 70):
                planned = PlannedEncode(encoder)
                self.assertTrue(torch.equal(planned(pixels, limit << 20), expected), limit)
                hosts.append(planned.report()["host_peak_bytes"])
                dry = PlannedEncode.plan(encoder, tuple(pixels.shape), limit << 20)
                self.assertEqual(dry["host_peak_bytes"], hosts[-1], limit)
        self.assertEqual(hosts[0], 0)
        self.assertGreater(hosts[2], 0)


if __name__ == "__main__":
    unittest.main()
