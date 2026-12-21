import { useEffect, useRef, useState } from "react";

import { siftScaleSpace } from "./api.js";

// Optional IPOL-SIFT teaching view. It never adds an operation to History and
// never changes the detector result; it only explains the Gaussian/DoG chain.
export default function SiftScaleSpacePanel({
  imageId, operations, sigma, layers, backend, ImageCanvas,
}) {
  const [image, setImage] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const request = useRef(0);

  useEffect(() => {
    request.current += 1;
    setImage(null);
    setError("");
    setBusy(false);
  }, [imageId, operations, sigma, layers]);

  async function showPreview() {
    const id = ++request.current;
    setBusy(true);
    setError("");
    try {
      const out = await siftScaleSpace(imageId, operations, sigma, layers);
      if (id === request.current) setImage(out);
    } catch (e) {
      if (id === request.current) setError(e.message);
    } finally {
      if (id === request.current) setBusy(false);
    }
  }

  return (
    <section className="sift-preview" aria-labelledby="sift-preview-title">
      <div className="sift-preview-head">
        <div>
          <h3 id="sift-preview-title">IPOL: Gaussian / DoG scale-space</h3>
          <p className="hint">
            First-octave teaching preview from IPOL-SIFT Sections 2 and 3.1.
            It is not OpenCV SIFT's internal pyramid and does not change your result.
          </p>
        </div>
        <button type="button" onClick={showPreview}
          disabled={busy || backend !== "server"}
          title={backend !== "server" ? "This preview needs the FastAPI backend" : undefined}>
          {busy ? "Building…" : image ? "Refresh scales" : "Show scales"}
        </button>
      </div>
      <p className="hint">
        σ₀ = {Number(sigma).toFixed(1)} · {layers} layer{layers === 1 ? "" : "s"}.
        Top: Gaussian images. Bottom: adjacent DoG differences with zero shown as mid-gray.
      </p>
      {error && <p className="error" role="alert">{error}</p>}
      {image && (
        <ImageCanvas
          image={image}
          label="SIFT Gaussian and DoG educational scale-space"
          note={`${image.width}×${image.height}`}
        />
      )}
    </section>
  );
}
