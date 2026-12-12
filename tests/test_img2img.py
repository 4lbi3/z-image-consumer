"""Image to image (docs/img2img.md): the input image, the strength, the plan, the request
from the page and, with a GPU, the planned VAE encode against diffusers' encoder."""

import base64
from collections import OrderedDict
from dataclasses import replace
import io
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

from PIL import Image
import torch

from zimage_consumer import budget, img2img, server
from zimage_consumer.engine import Engine, Request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402

GOOD = {"prompt": "a cat", "width": 256, "height": 256, "seed": 1, "vram_gib": 5.5, "ram_gib": 12.0, "mode": "exact"}


def picture(size=(256, 256), mode="RGB"):
    return Image.effect_noise(size, 60).convert(mode)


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
        self.assertEqual(img2img.fit_size(4000, 3000), (1184, 880))
        self.assertEqual(img2img.fit_size(640, 480), (640, 480))

    def test_what_is_not_an_image_is_a_value_error(self):
        with self.assertRaises(ValueError):
            img2img.open_image(io.BytesIO(b"not an image"))


class Requests(unittest.TestCase):
    def test_checked(self):
        self.assertEqual(request(strength=0.5).check().steps, 4)
        self.assertEqual(Request(**GOOD).check().steps, 8)
        for change in ({"strength": 0}, {"strength": 1.1}, {"strength": float("nan")}, {"strength": "0.5"},
                       {"strength": True}, {"image": picture((128, 256))}, {"image": picture(mode="L")},
                       {"image": "a path"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                request(**change).check()

    def test_the_metadata_has_the_hash_not_the_image(self):
        data = request(strength=0.5).public()
        self.assertNotIn("image", data)
        self.assertEqual((data["strength"], len(data["image_sha256"])), (0.5, 64))
        self.assertEqual(Request(**GOOD).public(), GOOD)

    def test_one_image_at_a_time(self):
        engine = Engine.__new__(Engine)
        asked = []
        engine._admitted = lambda requests, **options: asked.append((len(requests), options))
        self.assertEqual(engine.group_size([request(), request(seed=2)]), 1)
        self.assertEqual(asked, [(1, {})])
        with self.assertRaises(ValueError):
            engine._same_kind([request(), request(seed=2)])


class Plan(unittest.TestCase):
    def plan(self, steps, size=1024, **options):
        return budget.plan(synthetic.inventory(), synthetic.laptop(), size, size, 5.5, 12.0, img2img_steps=steps,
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
        self.assertFalse(engine._plan_options([asked], False)["image_encoded"])
        self.assertEqual(engine._images_bytes(asked, False), entry)
        engine.runtime.image_cache.put(asked.image_key(), torch.zeros(1, 32, 32, 32, dtype=torch.bfloat16))
        self.assertTrue(engine._plan_options([asked], False)["image_encoded"])
        self.assertFalse(engine._plan_options([asked], True)["image_encoded"])  # a new runtime has none
        self.assertFalse(engine._plan_options([request(image=picture())], False)["image_encoded"])
        self.assertEqual((engine._images_bytes(), engine._images_bytes(asked, True)), (entry, entry))
        self.assertEqual(engine._images_bytes(request(image=picture()), False), 2 * entry)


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


class Page(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.app = server.App.__new__(server.App)
        self.app.out = Path(self.tmp.name)
        self.app.images, self.app.prepared, self.app.images_lock = OrderedDict(), (None, None), threading.Lock()

    def add(self, image):
        raw = io.BytesIO()
        image.save(raw, "PNG")
        return self.app.add_image({"data": base64.b64encode(raw.getvalue()).decode()})

    def test_an_image_sent_is_the_requests(self):
        image = picture((512, 256))
        answer = self.add(image)
        self.assertEqual((answer["width"], answer["height"]), (512, 256))
        made = self.app.request({**GOOD, "width": 512, "image": answer["image"], "strength": 0.25})
        self.assertEqual((made.image.tobytes(), made.steps), (image.tobytes(), 2))
        other = self.app.request({**GOOD, "image": answer["image"]})  # another size: made again
        self.assertEqual(other.image.size, (256, 256))
        self.assertIsNone(self.app.request(GOOD).image)

    def test_an_image_the_server_does_not_have_is_refused_never_ignored(self):
        with self.assertRaises(ValueError):
            self.app.request({**GOOD, "image": "0" * 64})
        first = self.add(picture((64, 64)))["image"]
        for side in range(80, 80 + 16 * server.IMAGES_KEPT, 16):
            self.add(picture((side, side)))
        self.assertEqual(len(self.app.images), server.IMAGES_KEPT)
        with self.assertRaises(ValueError):
            self.app.request({**GOOD, "image": first})

    def test_a_result_as_the_input_and_nothing_outside_the_results(self):
        picture().save(self.app.out / "r.png")
        self.assertEqual(self.app.add_image({"file": "r.png"})["width"], 256)
        for name in ("../r.png", "a/r.png", 3, ".zic"):
            with self.assertRaises(ValueError):
                self.app.add_image({"file": name})

    def test_the_metadata_shown(self):
        def shown(**change):
            return server.public_metadata({
                "request": {**request(strength=0.5).public(), **change}, "exact": True, "pixels_sha256": "0" * 64,
                "profile": {"dit": "bf16", "text": "bf16", "decode": "exact"}, "seconds": {"total": 1},
                "predicted_seconds": 1})
        self.assertEqual(shown()["request"]["strength"], 0.5)
        self.assertEqual(shown()["request"]["seed"], "1")
        self.assertIsNone(shown(strength="<b>"))
        self.assertIsNone(shown(image_sha256="<b>"))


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
