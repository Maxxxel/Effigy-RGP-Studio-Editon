import { useEffect, useState } from "react";
import { api, type GeometryStatus, type Meta } from "./api";
import { useBusy } from "./hooks";

type Jobs = [string, object][];

// Use the same versioned job queue for a new model or a second pass on a raw mesh.
export function Geometry(props: { version: Meta; reference: Meta; submit: (jobs: Jobs, parent?: string) => Promise<string | null> }) {
  const [status, setStatus] = useState<GeometryStatus>();
  const [failed, setFailed] = useState(false);
  const [preset, choose] = useState("balanced");
  const [multiview, setViews] = useState(false);
  const [conditioning, setConditioning] = useState("image");
  const [seed, setSeed] = useState("");
  const [busy, run] = useBusy();
  const generate = props.version.step === "prep";
  useEffect(() => {
    api.geometry().then((s) => {
      setStatus(s);
      if (s.resolution < 1024) choose(s.resolution ? "preview" : "");
    }, () => setFailed(true));
  }, []);
  const ready = status && (generate ? status.vecshape : !!status.resolution);
  const valid = seed === "" || (Number.isInteger(Number(seed)) && Number(seed) >= 0 && Number(seed) < 2 ** 32);
  const fixed = seed === "" ? {} : { seed: Number(seed) };
  const launch = async () => {
    let reference: string | null = null;
    if (preset && conditioning === "normal") {
      reference = await props.submit([["normal", fixed]], props.reference.version);
      if (!reference) return;
    }
    const jobs: Jobs = generate ? [["vecshape", { preset: "int8", ...fixed }]] : [];
    if (preset) jobs.push(["direct3d", { preset, multiview, ...fixed, ...(reference ? { reference } : {}) }]);
    return props.submit(jobs, props.version.version);
  };
  return (
    <details>
      <summary>{generate ? "VecShape INT8 · optional geometry" : "Refine geometry with Direct3D V3 1.1"}</summary>
      {failed ? <p className="error">Could not check the geometry installation. Reload to retry.</p>
        : !status ? <p>Checking local files…</p>
        : !ready ? <p className="muted">Run <code>install-direct3d.bat</code> in the Effigy folder, then reload. Direct3D needs access to Meta’s DINOv3 ViT-H+ on Hugging Face.</p>
        : <div className="stack">
          <p className="muted">Each step saves a separate version. Use Prepare model afterwards to bake the refined detail into a game mesh.</p>
          {status.resolution > 0 ? (
            <label>
              Direct3D V3 1.1 INT8
              <select value={preset} onChange={(e) => choose(e.target.value)}>
                {generate && <option value="">Off · VecShape only</option>}
                <option value="preview">Preview · 512 · 4 steps</option>
                {status.resolution >= 1024 && <option value="balanced">Balanced · 1024 · 8 steps</option>}
                {status.resolution >= 1024 && <option value="detail">Detail · 1024 · 15 steps</option>}
                {status.resolution >= 1536 && <option value="ultra">Ultra · 1536 · 15 steps</option>}
              </select>
            </label>
          ) : <p className="muted">VecShape only. Install Direct3D V3 1.1 separately to refine the mesh.</p>}
          {preset && <label>
            Refinement reference
            <select value={conditioning} onChange={(e) => { setConditioning(e.target.value); if (e.target.value === "normal") setViews(false); }}>
              <option value="image">Original image</option>
              <option value="normal" disabled={!status.normals}>Predicted surface normals</option>
            </select>
            <small className="muted">Normals use Marigold 1.1 on the front image. The geometry generator keeps the original picture.</small>
            {!status.normals && <a href="#/setup?cap=normals">Set up surface normal prediction</a>}
          </label>}
          {preset && conditioning === "image" && props.reference.outputs.cameras && (
            <label className="check">
              <input type="checkbox" checked={multiview} onChange={(e) => setViews(e.target.checked)} />
              Use all views for refinement (slower)
            </label>
          )}
          <label>
            Geometry seed (optional)
            <input type="number" min="0" max="4294967295" step="1" value={seed} onChange={(e) => setSeed(e.target.value)} />
          </label>
          {!valid && <small className="error">Choose an integer from 0 to 4294967295.</small>}
          <button disabled={busy || !valid || (!generate && !preset) || (!!preset && conditioning === "normal" && !status.normals)} onClick={() => run(launch)}>
            {generate ? preset ? "Generate and refine" : "Generate with VecShape" : "Refine geometry"}
          </button>
        </div>}
    </details>
  );
}
