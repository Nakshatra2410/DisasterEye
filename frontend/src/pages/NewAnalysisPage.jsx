import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useAnalysis } from '../context/AnalysisContext';
import { ModelStatusBadge } from '../components/StatusBadges';
import { extractApiError, runAnalysis, uploadImagePair } from '../services/api';

function readImageDimensions(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      resolve({ url, width: img.naturalWidth, height: img.naturalHeight });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Unable to preview ${file.name} in browser (e.g. GeoTIFF may still upload to server).`));
    };
    img.src = url;
  });
}

export default function NewAnalysisPage() {
  const navigate = useNavigate();
  const { health, refreshAnalyses, loadAnalysis } = useAnalysis();

  const [preFile, setPreFile] = useState(null);
  const [postFile, setPostFile] = useState(null);
  const [preMeta, setPreMeta] = useState(null);
  const [postMeta, setPostMeta] = useState(null);
  const [modelType, setModelType] = useState('unet');
  const [includeExplainability, setIncludeExplainability] = useState(true);
  const [stage, setStage] = useState('idle'); // idle | uploading | analyzing | error
  const [uploadPct, setUploadPct] = useState(0);
  const [errorMsg, setErrorMsg] = useState(null);

  const handleFileChange = async (file, role) => {
    setErrorMsg(null);
    if (!file) return;

    if (role === 'pre') setPreFile(file);
    else setPostFile(file);

    try {
      const meta = await readImageDimensions(file);
      if (role === 'pre') setPreMeta(meta);
      else setPostMeta(meta);
    } catch {
      const fallback = { url: '', width: null, height: null };
      if (role === 'pre') setPreMeta(fallback);
      else setPostMeta(fallback);
    }
  };

  const dimsMismatch =
    preMeta?.width &&
    postMeta?.width &&
    (preMeta.width !== postMeta.width || preMeta.height !== postMeta.height);

  const selectedModelAvail = health?.models?.[modelType];
  const isModelUnavailable = selectedModelAvail?.status === 'unavailable';

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!preFile || !postFile) {
      setErrorMsg('Please select both a pre-disaster and a post-disaster image.');
      return;
    }
    if (dimsMismatch) {
      setErrorMsg(
        `Dimensions mismatch: Pre (${preMeta.width}x${preMeta.height}) vs Post (${postMeta.width}x${postMeta.height}). Both images must match.`
      );
      return;
    }

    setErrorMsg(null);
    setStage('uploading');
    setUploadPct(0);

    try {
      const uploaded = await uploadImagePair(preFile, postFile, (evt) => {
        if (evt.total) {
          setUploadPct(Math.round((evt.loaded * 100) / evt.total));
        }
      });

      setStage('analyzing');
      const result = await runAnalysis({
        analysisId: uploaded.analysis_id,
        modelType,
        includeExplainability,
        asyncMode: false,
      });

      await refreshAnalyses();
      await loadAnalysis(result.analysis_id);
      setStage('idle');
      navigate('/results');
    } catch (err) {
      setStage('error');
      setErrorMsg(extractApiError(err));
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">New Disaster Analysis</h1>
        <p className="text-sm text-slate-400">
          Upload aligned pre-disaster and post-disaster imagery to segment buildings and assess structural damage.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="space-y-6">
        {/* Paired Image Uploaders */}
        <div className="grid gap-5 md:grid-cols-2">
          {[
            { role: 'pre', title: 'Pre-Disaster Image (Baseline)', file: preFile, meta: preMeta },
            { role: 'post', title: 'Post-Disaster Image (Assessment)', file: postFile, meta: postMeta },
          ].map((slot) => (
            <div key={slot.role} className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-100">{slot.title}</h2>
                {slot.meta?.width && (
                  <span className="font-mono text-xs text-sky-300">
                    {slot.meta.width}&times;{slot.meta.height} px
                  </span>
                )}
              </div>

              <label className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/60 p-4 cursor-pointer hover:border-sky-500/60 transition min-h-[220px]">
                {slot.meta?.url ? (
                  <img
                    src={slot.meta.url}
                    alt={slot.title}
                    className="max-h-52 w-full object-contain rounded-lg"
                  />
                ) : (
                  <div className="text-center space-y-2">
                    <div className="text-xs font-medium text-slate-300">
                      Click to choose `.png`, `.jpg`, or `.tif`
                    </div>
                    <div className="text-[11px] text-slate-500">Max 25 MB per image</div>
                  </div>
                )}
                <input
                  type="file"
                  accept=".png,.jpg,.jpeg,.tif,.tiff"
                  className="hidden"
                  onChange={(e) => handleFileChange(e.target.files?.[0], slot.role)}
                />
              </label>

              {slot.file && (
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span className="truncate font-mono">{slot.file.name}</span>
                  <span>{(slot.file.size / (1024 * 1024)).toFixed(2)} MB</span>
                </div>
              )}
            </div>
          ))}
        </div>

        {/* Validation & Model Options */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h2 className="text-sm font-semibold text-slate-100">Inference Configuration</h2>

          <div className="grid gap-4 sm:grid-cols-2">
            {[
              {
                id: 'siamese',
                name: 'Siamese U-Net (Pre + Post Change Detection)',
                desc: 'Shared-weight dual encoder comparing before & after features.',
              },
              {
                id: 'unet',
                name: 'Baseline U-Net (Single Post-Disaster Image)',
                desc: 'Single-branch semantic segmentation benchmark.',
              },
            ].map((opt) => {
              const avail = health?.models?.[opt.id];
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setModelType(opt.id)}
                  className={`text-left rounded-xl border p-4 transition space-y-2 ${
                    modelType === opt.id
                      ? 'border-sky-500 bg-sky-500/10'
                      : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-white">{opt.name}</span>
                    <ModelStatusBadge status={avail?.status} epoch={avail?.epoch_trained} />
                  </div>
                  <p className="text-xs text-slate-400">{opt.desc}</p>
                </button>
              );
            })}
          </div>

          <label className="flex items-center gap-2.5 text-sm text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={includeExplainability}
              onChange={(e) => setIncludeExplainability(e.target.checked)}
              className="rounded border-slate-600 bg-slate-900 text-sky-500 focus:ring-sky-500"
            />
            <span>Generate Grad-CAM spatial attribution &amp; entropy uncertainty maps</span>
          </label>
        </div>

        {/* Alerts */}
        {dimsMismatch && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
            Dimension mismatch detected: Pre ({preMeta.width}&times;{preMeta.height}) does not match Post (
            {postMeta.width}&times;{postMeta.height}).
          </div>
        )}

        {selectedModelAvail?.status === 'smoke_test' && (
          <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
            Selected model currently uses unconverged <strong>smoke-test weights</strong>. Switch to{' '}
            <code>Baseline U-Net</code> if trained (25 epochs), or replace Siamese weights when Colab training completes.
          </div>
        )}

        {errorMsg && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
            {errorMsg}
          </div>
        )}

        {/* Progress & Submit */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="text-xs font-mono text-slate-400">
            {stage === 'uploading' && `Uploading paired imagery... ${uploadPct}%`}
            {stage === 'analyzing' && 'Running PyTorch segmentation, building extraction & Grad-CAM...'}
          </div>
          <button
            type="submit"
            disabled={!preFile || !postFile || dimsMismatch || isModelUnavailable || stage === 'uploading' || stage === 'analyzing'}
            className="rounded-xl bg-sky-500 px-6 py-3 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {stage === 'uploading'
              ? `Uploading (${uploadPct}%)...`
              : stage === 'analyzing'
                ? 'Analyzing Imagery...'
                : 'Run Damage Assessment'}
          </button>
        </div>
      </form>
    </div>
  );
}
