// Pose detection off the main thread (classic worker so MediaPipe can importScripts its wasm loader).
var exports = {};
var lm = null, busy = false;
self.onmessage = async function (e) {
  var m = e.data;
  if (m.type === 'init') {
    try {
      importScripts(m.base + '/vision_bundle_worker.js');
      var V = exports;
      var fs = await V.FilesetResolver.forVisionTasks(m.base);
      var buf = new Uint8Array(await (await fetch(m.base + '/pose_landmarker_lite.task')).arrayBuffer());
      self.postMessage({ type: 'stage' });
      var opt = function (d) { return { baseOptions: { modelAssetBuffer: buf, delegate: d },
        runningMode: 'VIDEO', numPoses: 1, minPoseDetectionConfidence: .5, minPosePresenceConfidence: .5, minTrackingConfidence: .5 }; };
      // GPU is usually 2-3x faster on phones; the page restarts this worker on CPU if GPU fails or hangs
      var dlg = m.gpu ? 'GPU' : 'CPU';
      try { lm = await V.PoseLandmarker.createFromOptions(fs, opt(dlg)); }
      catch (err) { dlg = dlg === 'GPU' ? 'CPU' : 'GPU'; lm = await V.PoseLandmarker.createFromOptions(fs, opt(dlg)); }
      self.postMessage({ type: 'ready', delegate: dlg });
    } catch (err) { self.postMessage({ type: 'error', msg: String(err && err.message || err) }); }
  } else if (m.type === 'frame') {
    var bmp = m.bmp;
    if (!lm) { bmp.close(); return; }
    var a = performance.now(), res = null;
    try { res = lm.detectForVideo(bmp, m.t); } catch (err) {}
    bmp.close();
    var out = { type: 'res', id: m.id, ms: performance.now() - a, lm: null, wl: null };
    if (res && res.landmarks && res.landmarks[0]) {
      out.lm = res.landmarks[0].map(function (p) { return { x: p.x, y: p.y, z: p.z, visibility: p.visibility }; });
      out.wl = res.worldLandmarks[0].map(function (p) { return { x: p.x, y: p.y, z: p.z }; });
    }
    self.postMessage(out);
  } else if (m.type === 'close') { try { lm && lm.close(); } catch (err) {} self.close(); }
};
