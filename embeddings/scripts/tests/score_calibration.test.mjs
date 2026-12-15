import assert from "node:assert/strict";
import test from "node:test";

import { MAX_CALIBRATION_PAIRS, scoreCalibration } from "../lib/score_calibration.mjs";

test("calibrates exactly when the collection has fewer than the pair limit", () => {
  const rows = [
    Int8Array.of(127, 0),
    Int8Array.of(127, 0),
    Int8Array.of(0, 127),
  ];

  assert.deepEqual(scoreCalibration(rows, 2), {
    floor: 0,
    ceiling: 1,
    pairs_used: 3,
    pairs_total: 3,
  });
});

test("uses a deterministic bounded pair sample for larger collections", () => {
  const rows = Array.from({ length: 500 }, (_, index) =>
    Int8Array.of(index % 2 === 0 ? 127 : -127, 0),
  );
  const first = scoreCalibration(rows, 2);
  const second = scoreCalibration(rows, 2);

  assert.deepEqual(first, second);
  assert.equal(first.pairs_used, MAX_CALIBRATION_PAIRS);
  assert.equal(first.pairs_total, (rows.length * (rows.length - 1)) / 2);
});

test("returns a neutral calibration when there are no image pairs", () => {
  assert.deepEqual(scoreCalibration([Int8Array.of(127)], 1), {
    floor: 0,
    ceiling: 1,
    pairs_used: 0,
    pairs_total: 0,
  });
});
