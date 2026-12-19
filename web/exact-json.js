"use strict";

// Keep integer tokens from the service and saved files exact, even beyond Number.
function readRecord(text) {
  return JSON.parse(text, (_key, value, context) => {
    if (typeof value !== "number" || Number.isSafeInteger(value)) return value;
    if (context && typeof JSON.rawJSON === "function") {
      if (/^-?\d+$/.test(context.source)) return BigInt(context.source);
      if (!Number.isFinite(value)) throw new Error("A JSON number exceeds the browser's numeric range.");
      return value;
    }
    if (!Number.isFinite(value) || Number.isInteger(value)) {
      const error = new Error("This result needs a browser that supports exact JSON integers.");
      error.name = "ExactIntegerError";
      throw error;
    }
    return value;
  });
}
