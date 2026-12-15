import { QUANT_SCALE } from "../../../assets/embeddings/embedding-core.mjs";

export const MAX_CALIBRATION_PAIRS = 100_000;
const CALIBRATION_FLOOR_PERCENTILE = 0.05;

function createRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 0x1_0000_0000;
  };
}

function pairAtIndex(index, count) {
  let low = 0;
  let high = count - 2;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    const pairsBeforeMiddle = (middle * (2 * count - middle - 1)) / 2;
    if (pairsBeforeMiddle <= index) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }

  const pairsBeforeRow = (low * (2 * count - low - 1)) / 2;
  return [low, low + 1 + index - pairsBeforeRow];
}

/**
 * Estimate the collection's low-percentile pair similarity for score display.
 * The exact path is used up to MAX_CALIBRATION_PAIRS; larger collections use
 * a deterministic stratified sample so build time and memory stay bounded.
 */
export function scoreCalibration(quantizedRows, dim) {
  const count = quantizedRows.length;
  const pairsTotal = (count * (count - 1)) / 2;
  if (pairsTotal === 0) {
    return { floor: 0, ceiling: 1, pairs_used: 0, pairs_total: 0 };
  }

  const pairsUsed = Math.min(pairsTotal, MAX_CALIBRATION_PAIRS);
  const similarities = new Array(pairsUsed);
  const rescale = 1 / (QUANT_SCALE * QUANT_SCALE);

  function addPair(sampleIndex, a, b) {
    let dot = 0;
    const rowA = quantizedRows[a];
    const rowB = quantizedRows[b];
    for (let i = 0; i < dim; i += 1) {
      dot += rowA[i] * rowB[i];
    }
    similarities[sampleIndex] = dot * rescale;
  }

  if (pairsTotal <= MAX_CALIBRATION_PAIRS) {
    let sampleIndex = 0;
    for (let a = 0; a < count; a += 1) {
      for (let b = a + 1; b < count; b += 1) {
        addPair(sampleIndex, a, b);
        sampleIndex += 1;
      }
    }
  } else {
    const random = createRandom(0x9e3779b9 ^ count ^ dim);
    for (let sampleIndex = 0; sampleIndex < pairsUsed; sampleIndex += 1) {
      const pairIndex = Math.floor(((sampleIndex + random()) * pairsTotal) / pairsUsed);
      const [a, b] = pairAtIndex(pairIndex, count);
      addPair(sampleIndex, a, b);
    }
  }

  similarities.sort((a, b) => a - b);
  const floor = similarities[Math.floor(similarities.length * CALIBRATION_FLOOR_PERCENTILE)];
  return {
    floor: Number(floor.toFixed(6)),
    ceiling: 1,
    pairs_used: pairsUsed,
    pairs_total: pairsTotal,
  };
}
