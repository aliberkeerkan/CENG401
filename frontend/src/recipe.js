// Portable, SimpleITK-inspired experiment recipes: processing steps and
// settings, never the image itself. The backend still validates every imported
// operation through the existing /process endpoint before state is replaced.

export const RECIPE_KIND = "image-lab-operation-recipe";
export const RECIPE_VERSION = 1;
export const MAX_RECIPE_BYTES = 256 * 1024;

const plainObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);

function checkPortableReference(op, index) {
  if (op?.params?.reference_id) {
    throw new Error(
      `Recipe step ${index + 1} uses another uploaded image as a reference. `
      + "That image is not included in a recipe, so this step is not portable.",
    );
  }
}

export function createRecipe(operations, source = {}) {
  if (!Array.isArray(operations) || operations.length === 0) {
    throw new Error("Apply at least one operation before exporting a recipe.");
  }
  operations.forEach(checkPortableReference);
  return {
    kind: RECIPE_KIND,
    version: RECIPE_VERSION,
    created_at: new Date().toISOString(),
    source: {
      name: String(source.name || "image"),
      width: Number(source.width) || null,
      height: Number(source.height) || null,
    },
    operations: JSON.parse(JSON.stringify(operations)),
  };
}

export function parseRecipe(text) {
  let recipe;
  try {
    recipe = JSON.parse(text);
  } catch {
    throw new Error("This recipe is not valid JSON.");
  }
  if (!plainObject(recipe) || recipe.kind !== RECIPE_KIND || recipe.version !== RECIPE_VERSION) {
    throw new Error("This is not a supported Image Lab recipe (version 1).");
  }
  const operations = recipe.operations;
  if (!Array.isArray(operations) || operations.length === 0 || operations.length > 50) {
    throw new Error("A recipe must contain between 1 and 50 operations.");
  }
  for (const [index, op] of operations.entries()) {
    if (!plainObject(op) || typeof op.type !== "string" || !op.type) {
      throw new Error(`Recipe step ${index + 1} has no valid operation type.`);
    }
    if (op.params !== undefined && op.params !== null && !plainObject(op.params)) {
      throw new Error(`Recipe step ${index + 1} has invalid parameters.`);
    }
    checkPortableReference(op, index);
  }
  return { ...recipe, operations: JSON.parse(JSON.stringify(operations)) };
}
