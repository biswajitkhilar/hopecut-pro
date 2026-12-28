"""Run with the private SAM 3.1 interpreter. No checkpoint or network needed."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import cv2 as cv
import numpy as np

spec = importlib.util.spec_from_file_location("worker", Path(__file__).parents[1] / "src" / "sam31.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class Edges(unittest.TestCase):
    def test_independent_parts_and_openings_survive_a_single_polygon(self):
        a = np.zeros((100, 200), dtype=np.float32)
        a[5:90, 10:110] = 1
        a[25:70, 30:90] = 0
        a[10:20, 140:150] = 1
        a[55:80, 165:185] = 1
        p = np.float32(worker.trace(a)) * [200, 100]
        ring = np.float32(p)
        for sample in [(15, 22), (145, 15), (172, 68)]:
            self.assertGreater(cv.pointPolygonTest(ring, sample, False), 0)
        for sample in [(53, 33), (154, 49)]:
            self.assertLess(cv.pointPolygonTest(ring, sample, False), 0)

    def test_uncertain_edge_follows_colour_even_at_same_luminance(self):
        rgb = np.zeros((64, 120, 3), np.uint8)
        rgb[:, :60] = [255, 0, 0]
        rgb[:, 60:] = [0, 130, 0]
        logits = np.tile(np.clip((61.5 - np.arange(120)) / 4, -2, 2), (64, 1)).astype(np.float32)
        result = worker.edge(rgb, logits)
        self.assertGreater(result[30, 59], result[30, 60] + 0.3)
        self.assertTrue(np.isfinite(result).all())
        self.assertLess(np.count_nonzero(result[:, 60:] > 0.5), np.count_nonzero(logits[:, 60:] > 0))

    def test_confident_thin_finger_is_preserved(self):
        a = np.full((64, 96), -5, np.float32)
        a[12:56, 47:50] = 5
        rgb = np.zeros((*a.shape, 3), np.uint8)
        rgb[a > 0] = [220, 163, 98]
        self.assertTrue((worker.edge(rgb, a)[20:47, 48] > 0.5).all())


class SourceEdges(unittest.TestCase):
    def test_saved_path_uses_fractional_coverage_on_both_edges(self):
        alpha = np.zeros((420, 1632), np.float32)
        alpha[35:370, 123:981] = 1
        alpha[35:370, 122] = .4
        alpha[35:370, 981] = .6
        path = np.array(worker.trace(alpha))*[1632, 420]
        self.assertAlmostEqual(path[:, 0].min(), 122.5+1/6, places=3)
        self.assertAlmostEqual(path[:, 0].max(), 981.5+1/6, places=3)

    def test_recovers_large_foreground_and_background_errors_on_blurred_edges(self):
        rgb = np.full((540, 960, 3), 44, np.uint8)
        rgb[:, 220:737] = [207, 165, 120]
        blurred = cv.GaussianBlur(rgb, (41, 41), 7)
        alpha = np.zeros((180, 320), np.float32)
        alpha[:, 83:255] = 1  # 29 pixels missing on the left, 28 extra on the right
        result = worker.native_matte(blurred, alpha)
        for row in result[80:-80:50]:
            indices = np.flatnonzero(row >= 128)
            self.assertLessEqual(abs(indices[0]-220), 3)
            self.assertLessEqual(abs(indices[-1]-736), 3)

    def test_wide_search_does_not_merge_two_adjacent_narrow_parts(self):
        alpha = np.zeros((180, 320), np.float32)
        alpha[30:145, 100:115] = alpha[32:147, 118:131] = 1
        rgb = cv.resize((alpha*210).astype(np.uint8), (960, 540), interpolation=cv.INTER_NEAREST)
        result = worker.native_matte(cv.cvtColor(rgb, cv.COLOR_GRAY2RGB), alpha)
        self.assertTrue((result[130:400, [320, 375]] > 127).all())
        self.assertTrue((result[130:400, 350] < 127).all())

    def test_native_pixels_pull_both_sides_of_a_misplaced_outline_into_place(self):
        img = np.zeros((270, 480, 3), np.uint8)
        img[:, 139:337] = [192, 100, 80]
        a = np.zeros((90, 160), np.float32)
        a[:, 44:110] = 1
        before = cv.resize(a, (480, 270)) > .5
        truth = img[:, :, 0] != 0
        result = worker.native_matte(img, a)
        self.assertEqual(result.shape, img.shape[:2])
        self.assertLess(np.sum((result > 127) != truth), np.sum(before != truth)*.4)
        self.assertTrue(np.any((result > 0) & (result < 255)))

    def test_still_edge_reduces_motion_from_coarse_mask_jitter(self):
        img = np.zeros((270, 480, 3), np.uint8)
        img[:, 240:] = [80, 130, 220]
        matte = []
        for start in (78, 82):
            a = np.zeros((90, 160), np.float32)
            a[:, start:] = 1
            matte.append(worker.native_matte(img, a))
        self.assertLess(np.mean(cv.absdiff(*matte)), 1)
        self.assertTrue((matte[0][:, -1] > 127).all())

    def test_preserves_narrow_finger_and_openings_on_a_flat_background(self):
        img = np.full((270, 480, 3), 70, np.uint8)
        a = np.zeros((90, 160), np.float32)
        a[40:86, 20:120] = 1
        a[5:45, 41:44] = 1
        a[5:45, 48:51] = 1
        a[60:70, 80:90] = 0
        a[15, 130] = 1
        fixed = worker.native_matte(img, a)
        self.assertGreater(fixed[55, 127], 127)
        self.assertGreater(fixed[55, 148], 127)
        for y, x in [(55, 137), (195, 255), (46, 391)]:
            self.assertLess(fixed[y, x], 127)
        self.assertFalse(worker.native_matte(img, a*0).any())

    def test_tiny_opening_needs_evidence_in_source_pixels(self):
        img = np.full((540, 960, 3), 165, np.uint8)
        a = np.ones((180, 320), np.float32)
        a[75:83, 100:108] = 0
        a[75:83, 200:208] = 0
        img[225:249, 600:624] = 15
        matte = worker.native_matte(img, a)
        self.assertGreater(matte[237, 312], 127)
        self.assertLess(matte[237, 612], 127)

    def test_short_highlight_does_not_split_a_continuous_surface(self):
        img = np.full((1620, 2880, 3), 108, np.uint8)
        img[450:462, 700:730] = 180
        alpha = np.ones((540, 960), np.float32)
        alpha[150:168, 232:234] = 0
        alpha[:168, 532:534] = 0
        result = worker.native_matte(img, alpha)
        self.assertGreater(result[475, 699], 127)
        self.assertLess(result[475, 1599], 127)

    def test_small_sources_keep_original_size_and_adaptive_tracking(self):
        tracker = worker.SourceTracker.__new__(worker.SourceTracker)
        frame = np.zeros((720, 405, 3), np.uint8)
        alpha = np.ones(frame.shape[:2], np.float32)
        with patch.object(tracker, "step", return_value=alpha) as motion:
            result = tracker.process(frame, {"op": "step", "dense": False})
        self.assertIs(motion.call_args[0][0], frame)
        self.assertFalse(motion.call_args[1]["dense"])
        self.assertIs(result, alpha)

    def test_full_size_frame_reaches_the_encoder_and_native_edge_pass(self):
        tracker = worker.SourceTracker.__new__(worker.SourceTracker)
        frame = np.zeros((2160, 3840, 3), np.uint8)
        matte = np.zeros((720, 1280), np.float32)
        with patch.object(tracker, "step", return_value=matte) as motion:
            result = tracker.process(frame, {"op": "step", "dense": True})
        self.assertIs(tracker.source, frame)
        self.assertEqual(motion.call_args[0][0].shape[:2], matte.shape)
        self.assertTrue(motion.call_args[1]["dense"])
        self.assertEqual(result.shape, frame.shape[:2])
        with patch.object(worker.LocalTracker, "encode") as encoder:
            tracker.encode(tracker.current)
            self.assertIs(encoder.call_args[0][0], frame)


class Sampling(unittest.TestCase):
    def test_steady_frame_moves_the_matte_without_replacing_subject_memory(self):
        tracker = worker.SourceTracker.__new__(worker.SourceTracker)
        tracker.age = 0
        tracker.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        tracker.gray = np.zeros((96, 160), np.uint8)
        tracker.grid = np.indices(tracker.gray.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)
        tracker.rotating = tracker.crossing = None
        tracker.motion_alpha = np.zeros(tracker.gray.shape, np.float32)
        tracker.motion_alpha[20:80, 40:110] = 1
        subject = worker.Subject.__new__(worker.Subject)
        subject.mask = 10*tracker.motion_alpha-5
        subject.missing = 0
        tracker.subjects = [subject]
        expected = tracker.motion_alpha.copy()
        with patch.object(tracker, "encode", side_effect=AssertionError("unexpected inference")):
            result = tracker.step(np.zeros((96, 160, 3), np.uint8))
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(subject.mask, 10*expected-5)
        self.assertFalse(tracker.anchor)

    def test_motion_lost_track_and_refresh_limits(self):
        tracker = worker.SourceTracker.__new__(worker.SourceTracker)
        reliable = np.ones((64, 100), bool)
        motion = np.zeros((32, 50, 2), np.float32)
        tracker.subjects = []
        tracker.age = 5
        self.assertFalse(tracker.refresh_needed(False, reliable, motion))
        self.assertTrue(tracker.refresh_needed(True, reliable, motion))
        tracker.age = 12
        self.assertTrue(tracker.refresh_needed(False, reliable, motion))
        motion[:8, :, 0] = 2
        tracker.age = 5
        self.assertTrue(tracker.refresh_needed(False, reliable, motion))
        tracker.age = 1
        self.assertFalse(tracker.refresh_needed(False, reliable, motion))
        motion[:8, :, 0] = 7
        self.assertTrue(tracker.refresh_needed(False, reliable, motion))
        motion.fill(0)
        self.assertTrue(tracker.refresh_needed(False, ~reliable, motion))
        subject = worker.Subject.__new__(worker.Subject)
        subject.missing = 1
        tracker.subjects = [subject]
        self.assertTrue(tracker.refresh_needed(False, reliable, motion))


class EdgeHistory(unittest.TestCase):
    def setUp(self):
        self.history = worker.EdgeHistory()
        self.rgb = np.full((120, 180, 3), 80, np.uint8)
        self.alpha = np.zeros((120, 180), np.float32)
        self.alpha[25:95, 30:135] = 1
        self.history.update(self.rgb, self.alpha)

    def test_intermittent_jitter_is_filtered_without_changing_the_input(self):
        noisy = self.alpha.copy()
        noisy[40:60, 30:34] = 0
        self.assertGreater(self.history.update(self.rgb, noisy)[50, 31], .5)
        self.assertEqual(noisy[50, 31], 0)
        for _ in range(6):
            result = self.history.update(self.rgb, noisy)
        self.assertLess(result[50, 31], .5)

    def test_moving_subject_leaves_no_trail(self):
        moved = np.roll(self.alpha, 8, axis=1)
        self.rgb[25:95, 30:38] = [180, 25, 90]
        self.rgb[25:95, 135:143] = [60, 140, 60]
        fixed = self.history.update(self.rgb, moved)
        np.testing.assert_array_equal(fixed >= .5, moved >= .5)
        self.assertFalse(self.history.update(self.rgb, moved*0).any())


class Crossings(unittest.TestCase):
    def test_foreground_fragments_reconnect_only_inside_group(self):
        rgb = np.full((160, 220, 3), 50, np.uint8)
        seed = np.zeros(rgb.shape[:2], np.float32)
        seed[40:120, 20:95] = 1
        seed[40:120, 150:190] = 1
        rgb[seed > 0] = [188, 144, 76]
        recovery = worker.Crossing(rgb, seed)
        # Two identical narrow extensions. Only one lies between selected subjects.
        rgb[70:85, 95:129] = rgb[70:85, 190:218] = [188, 144, 76]
        restored = recovery.recover(rgb, seed)
        self.assertGreater(restored[75, 110], 0.5)
        self.assertLess(restored[75, 205], 0.5)
        self.assertLess(restored[75, 140], 0.5)
        self.assertFalse(recovery.recover(rgb, seed * 0).any())

    def test_common_background_colour_cannot_grow_the_selection(self):
        rgb = np.full((120, 140, 3), 127, np.uint8)
        alpha = np.zeros(rgb.shape[:2], np.float32)
        alpha[20:100, 20:60] = 1
        alpha[20:100, 63:120] = 1
        np.testing.assert_equal(worker.Crossing(rgb, alpha).recover(rgb, alpha), alpha)


class DecoderProfile(unittest.TestCase):
    def test_only_single_positive_clicks_use_specialized_decoder(self):
        tracker = worker.LocalTracker.__new__(worker.LocalTracker)
        tracker.decoder = object()
        tracker.click_decoder = object()
        click = [[.5, .6, 1]]
        with patch.object(worker, "prompt_mask") as predict:
            tracker.select({}, click, (64, 64))
            self.assertIs(predict.call_args.args[0], tracker.click_decoder)
            for group in (click + [[.4, .5, 0]], [[.1, .2, 2], [.5, .6, 3]], [[.5, .6, 0]]):
                tracker.select({}, group, (64, 64))
                self.assertIs(predict.call_args.args[0], tracker.decoder)
            tracker.select({}, click, (64, 64), correction=True)
            self.assertIs(predict.call_args.args[0], tracker.decoder)

    def test_default_and_incomplete_profiles(self):
        with patch.object(worker, "graph"), patch.dict(worker.os.environ, {"HOPECUT_SAM31_PROFILE": ""}):
            tracker = worker.LocalTracker("default")
            self.assertIs(tracker.click_decoder, tracker.decoder)
            self.assertEqual(tracker.video_root, tracker.root)
            worker.os.environ["HOPECUT_SAM31_PROFILE"] = "partial"
            with self.assertRaisesRegex(ValueError, "complete local"):
                worker.LocalTracker("default")


class SurfaceDetails(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((100, 120, 3), 21, np.uint8)
        self.rgb[15:75, 30:85] = 178
        self.rgb[53:86, 30:85] = 46
        self.all = np.zeros((100, 120), np.uint8)
        self.all[15:86, 30:85] = 1
        self.subject = worker.FixedSurface(np.s_[0:100, 0:120], self.rgb, self.all)
        self.alpha = self.all.astype(np.float32)
        self.alpha[68:] = 0
        self.alpha[40:58, :44] = 1

    def test_dark_mount_recovered_without_cutting_crossing_hand(self):
        out = cv.resize(self.alpha, (360, 300))*255
        out = out.astype(np.uint8)
        self.subject.fit(cv.resize(self.rgb, (360, 300)), self.alpha.shape)
        self.subject.fit_shadow(self.all)
        self.assertTrue(self.subject.apply(self.rgb, self.alpha, out))
        self.assertGreater(out[3*81, 3*54], 127)
        self.assertTrue(np.all(out[3*49, 10:140] > 127))
        self.assertEqual(out[3*94, 3*54], 0)
        self.assertEqual(self.alpha[81, 54], 0)

    def test_surface_needs_contrast_and_live_support(self):
        out = np.zeros((200, 240), np.uint8)
        self.assertFalse(self.subject.apply(self.rgb, self.alpha*0, out))
        self.assertFalse(self.subject.apply(np.full_like(self.rgb, 32), self.alpha, out))
        self.assertFalse(out.any())

    def test_brief_foreground_crossing_can_recover_only_after_confirmation(self):
        out = np.zeros((200, 240), np.uint8)
        crossing = self.rgb.copy()
        crossing[:, 40:105] = [240, 125, 52]
        selected = self.all.astype(np.float32)
        selected[:, 40:105] = 1
        selected[70:, 30:40] = 0
        self.assertFalse(self.subject.apply(crossing, selected, out))
        self.assertTrue(self.subject.apply(self.rgb, self.alpha, out))
        out.fill(0)
        self.assertTrue(self.subject.apply(crossing, selected, out))
        self.assertGreater(out[158, 69], 127)
        self.assertFalse(self.subject.apply(crossing, selected*0, out))
        self.assertFalse(self.subject.apply(crossing, selected, out))

    def test_no_extra_prediction_for_clipped_or_sparse_subjects(self):
        for mask in [np.roll(self.all, -30, axis=1), np.eye(100, 120, dtype=np.uint8)]:
            self.assertIsNone(worker.FixedSurface.create(None, self.rgb, mask))

    def test_disagreement_between_close_ups_does_not_extend_mask(self):
        rgb = np.zeros((300, 360, 3), np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[90:170, 110:190] = 1
        a = np.zeros((120, 120), np.uint8)
        a[20:100, 20:100] = 1
        b = np.roll(a, 23, axis=0)
        with patch.object(worker.LocalTracker, 'encode', return_value={}), \
                patch.object(worker, 'prompt_mask', side_effect=[a, b]):
            model = worker.LocalTracker.__new__(worker.LocalTracker)
            model.decoder = None
            self.assertIsNone(worker.FixedSurface.create(model, rgb, mask))


class HubSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.cap = np.zeros((180, 180), np.uint8)
        points = np.int32([[62, 38], [117, 38], [125, 46], [125, 58], [55, 58], [55, 46]])
        cv.fillConvexPoly(self.cap, points, 1)
        self.matte = self.cap * 255
        self.matte[63:100, 39:144] = 255
        self.matte[54:65, 93:103] = 255
        self.matte[48:60, 58:78] = 0
        self.surface = worker.HubSurface(self.cap, (0, 0), self.cap.shape)

    def test_bright_seam_and_missing_shoulder_join_without_filling_openings(self):
        for scale in (1, 3, 2):
            with self.subTest(scale=scale):
                image = cv.resize(self.matte, (180*scale,)*2, interpolation=cv.INTER_NEAREST)
                before = image.copy()
                self.assertTrue(self.surface.apply(image))
                for x, y in [(65, 53), (82, 60), (113, 61)]:
                    self.assertEqual(before[y*scale, x*scale], 0)
                    self.assertGreater(image[y*scale, x*scale], 127)
                self.assertTrue(np.all(image >= before))
                for x, y in [(30, 55), (150, 48), (90, 33), (140, 47)]:
                    self.assertEqual(image[y*scale, x*scale], 0)

    def test_no_bridge_when_either_surface_is_missing(self):
        for frame in (self.cap*255, self.matte.copy(), np.zeros_like(self.matte)):
            if np.any(frame[80]):
                frame[:62] = 0
            before = frame.copy()
            self.assertFalse(self.surface.apply(frame))
            np.testing.assert_array_equal(frame, before)

    def test_explicit_exclusion_is_preserved(self):
        surface = worker.HubSurface(self.cap, (0, 0), self.cap.shape, [(65/180, 53/180)])
        before = self.matte.copy()
        self.assertFalse(surface.apply(self.matte))
        np.testing.assert_array_equal(self.matte, before)


class TurningWheel(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((256, 256, 3), np.uint8)
        self.body = np.zeros(self.rgb.shape[:2], np.uint8)
        cv.circle(self.body, (128, 128), 100, 1, 18)
        cv.rectangle(self.body, (26, 116), (230, 140), 1, -1)
        cv.circle(self.body, (128, 128), 41, 1, -1)
        self.rgb[self.body > 0] = (85, 90, 96)
        cv.circle(self.rgb, (158, 129), 10, (245, 42, 10), -1)
        cv.circle(self.rgb, (105, 142), 7, (5, 180, 235), -1)
        paddle = np.zeros_like(self.body)
        cv.rectangle(paddle, (179, 91), (192, 126), 1, -1)
        self.rgb[paddle > 0] = (185, 190, 190)
        self.tracker = worker.RotatingDetail.create(self.rgb, [self.body, paddle])

    def test_rim_recovers_button_but_keeps_spoke_opening_and_hand(self):
        fit = worker.RimFit(self.tracker)
        alpha = self.body.astype(np.float32)
        alpha[118:137, :60] = 1
        alpha[123:133, 125:130] = 0
        result = fit.repair(alpha, 0, "hub")
        self.assertEqual(alpha[128, 127], 0.)
        self.assertEqual(result[128, 127], 1.)
        self.assertEqual(result[65, 128], 0.)
        source = cv.resize(self.rgb, (512, 512))
        out = cv.resize((result*255).astype(np.uint8), (512, 512))
        self.assertTrue(fit.apply(source, result, out, 0, "hub"))
        self.assertTrue(np.all(out[256, :64] >= 127))
        self.assertEqual(out[130, 256], 0)

    def test_rim_skips_unresolved_angle_and_missing_subject(self):
        fit = worker.RimFit(self.tracker)
        alpha = self.body.astype(np.float32)
        out = np.zeros((512, 512), np.uint8)
        self.assertIs(fit.repair(alpha, 65, "unresolved"), alpha)
        self.assertFalse(fit.apply(self.rgb, alpha*0, out, 0, "hub"))
        self.assertFalse(fit.apply(self.rgb, alpha, out, 65, "unresolved"))
        self.assertFalse(out.any())

    def test_paddle_follows_rotation_but_opening_is_preserved(self):
        self.assertIsNotNone(self.tracker)
        mat = cv.getRotationMatrix2D((128, 128), -20, 1)
        rgb = cv.warpAffine(self.rgb, mat, (256, 256))
        mask = cv.warpAffine(self.body.astype(np.float32), mat, (256, 256))
        fixed = self.tracker.restore(rgb, mask)
        x, y = np.rint(mat @ [185, 100, 1]).astype(int)
        self.assertLess(mask[y, x], 0.5)
        self.assertGreater(fixed[y, x], 0.5)
        self.assertLess(fixed[100, 185], 0.5)

    def test_weak_orientation_or_lost_subject_preserves_the_model_mask(self):
        alpha = self.body.astype(np.float32)
        np.testing.assert_equal(self.tracker.restore(self.rgb*0, alpha), alpha)
        self.assertFalse(self.tracker.restore(self.rgb, alpha*0).any())

    def test_visible_rim_mark_recovers_a_turn_when_arm_hides_the_hub(self):
        # A rotating stripe is visible beyond the occluded centre.
        cv.rectangle(self.rgb, (122, 20), (134, 41), (244, 244, 244), -1)
        tracker = worker.RotatingDetail.create(self.rgb, [self.body])
        mat = cv.getRotationMatrix2D((128, 128), -8, 1)
        frame = cv.warpAffine(self.rgb, mat, (256, 256))
        cv.circle(frame, (128, 128), 75, (115, 115, 115), -1)
        self.assertIsNotNone(tracker.align(frame))
        self.assertEqual(tracker.source, "rim")
        self.assertLess(abs(tracker.angle - 8), 3)
        self.assertIsNone(tracker.align(np.zeros_like(frame)))

    def test_endpoint_never_reinstates_explicit_subtractions(self):
        positive = [[.4, .5, 1]]
        negative = [[.7, .5, 0]]
        candidate = worker.RotatingDetail.reference(None, self.rgb, self.rgb, [positive, negative], self.body)
        self.assertIsNone(candidate)

    def test_missing_endpoint_keeps_regular_tracking_available(self):
        fallback = worker.RotatingDetail.reference(None, self.rgb, None, [[[.4, .5, 1]]], self.body)
        self.assertIsNone(fallback)

    def test_solid_disk_does_not_enable_attachment_tracking(self):
        disk = np.zeros_like(self.body)
        cv.circle(disk, (128, 128), 90, 1, -1)
        self.assertIsNone(worker.RotatingDetail.create(self.rgb, [disk]))


class StationarySurface(unittest.TestCase):
    def setUp(self):
        self.img = np.full((160, 220, 3), 35, np.uint8)
        self.img[40:120, 35:185] = [120, 142, 152]
        self.alpha = (self.img[:, :, 0] > 100).astype(np.float32)
        self.tracker = worker.StationaryDetail(self.img, self.alpha)
        for _ in range(30):
            self.tracker.restore(self.img, self.alpha)
        self.broken = self.alpha.copy()
        self.broken[65:105, 90:145] = 0

    def test_brief_hole_is_repaired_then_forgotten(self):
        result = self.tracker.restore(self.img, self.broken)
        self.assertGreater(result[80, 120], 0.5)
        for _ in range(60):
            result = self.tracker.restore(self.img, self.broken)
        self.assertLess(result[80, 120], 0.5)

    def test_desk_at_same_luminance_stays_outside_the_mask(self):
        revealed = self.img.copy()
        revealed[65:105, 90:145] = [199, 119, 67]
        result = self.tracker.restore(revealed, self.broken)
        self.assertLess(result[80, 120], .5)

    def test_departing_subject_leaves_no_old_mask(self):
        self.img[65:105, 90:145] = 35
        result = self.tracker.restore(self.img, self.broken)
        self.assertLess(result[80, 120], 0.5)
        self.assertFalse(self.tracker.restore(self.img, self.alpha*0).any())


class LostTrack(unittest.TestCase):
    def setUp(self):
        self.obj = worker.Subject.__new__(worker.Subject)
        self.obj.bank = {"frame_image": np.zeros((1, 1))}
        self.obj.prompt = {}
        self.obj.mask = np.full((32, 32), -3, np.float32)
        self.obj.mask[10:26, 10:22] = 3
        self.obj.missing = 0
        self.obj.first = False

    def update(self, reliable):
        out = {"scores": np.array([-2.]), "masks": np.zeros((1, 1, 32, 32))}
        with patch.object(worker, "infer", return_value=out):
            self.obj.update([None, None], {}, self.obj.mask.copy(), np.full((32, 32), reliable))

    def test_brief_dropout_uses_motion_without_updating_model_memory(self):
        original = self.obj.bank
        self.update(True)
        self.assertGreater(self.obj.mask[18, 16], 0)
        self.assertIs(original, self.obj.bank)
        for _ in range(3):
            self.update(True)
        self.assertFalse((self.obj.mask > 0).any())

    def test_changed_background_does_not_keep_a_ghost(self):
        self.update(False)
        self.assertFalse((self.obj.mask > 0).any())


if __name__ == "__main__":
    unittest.main()
