// Parsing / validation for the landmark JSON that the user pastes into the predict panel.
import type { Handedness, Landmarks } from "../api/types";
import samples from "./samples.json";

export const NUM_LANDMARKS = 21;
export const NUM_COORDS = 3;
export const FEATURE_DIM = NUM_LANDMARKS * NUM_COORDS;

export interface ParsedLandmarks {
  landmarks: Landmarks;
  handedness?: Handedness;
}

export class LandmarkParseError extends Error {}

const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

/**
 * Accepts three shapes: 21x3 nested list, flat list of 63 numbers, or an object
 * `{landmarks, handedness?}` (the same body the API takes). Throws LandmarkParseError
 * with a message that is safe to show in the UI.
 */
export function parseLandmarks(text: string): ParsedLandmarks {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    throw new LandmarkParseError("not valid JSON");
  }

  let handedness: Handedness | undefined;
  if (data && typeof data === "object" && !Array.isArray(data)) {
    const obj = data as { landmarks?: unknown; handedness?: unknown };
    if (obj.handedness === "Left" || obj.handedness === "Right") handedness = obj.handedness;
    data = obj.landmarks;
  }
  if (!Array.isArray(data)) {
    throw new LandmarkParseError("expected a list of 21x3 points or 63 numbers");
  }

  if (data.length === NUM_LANDMARKS && data.every(Array.isArray)) {
    const rows = data as unknown[][];
    if (!rows.every((r) => r.length === NUM_COORDS && r.every(isNumber))) {
      throw new LandmarkParseError("every landmark must be 3 finite numbers [x, y, z]");
    }
    return { landmarks: rows as number[][], handedness };
  }
  if (data.length === FEATURE_DIM && data.every(isNumber)) {
    return { landmarks: data as number[], handedness };
  }
  throw new LandmarkParseError(
    `expected ${NUM_LANDMARKS}x${NUM_COORDS} points or ${FEATURE_DIM} numbers, got ${data.length} items`,
  );
}

/** Pretty-print landmarks one point per line so a pasted sample stays readable. */
export function formatLandmarks(landmarks: number[][]): string {
  return `[\n${landmarks.map((p) => `  [${p.join(", ")}]`).join(",\n")}\n]`;
}

export interface Sample {
  label: string;
  handedness: Handedness;
  landmarks: number[][];
}

// mẫu landmark thô, mỗi cử chỉ một cái (không cần webcam)
// one raw landmark sample per gesture, taken from tests/fixtures/landmarks/samples.csv
export const SAMPLES: Sample[] = samples as Sample[];
