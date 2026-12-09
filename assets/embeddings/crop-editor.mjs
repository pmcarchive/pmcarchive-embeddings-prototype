/**
 * Lightweight, zero-dependency HTML5 Canvas crop & 90°-rotate editor.
 *
 * Designed for reverse-image search on print marks:
 *  - Defaults to the full uploaded image (zero extra steps for clean uploads).
 *  - Users can optionally click/touch-and-drag to select a tight region around
 *    a single chop, drag inside the selection to reposition it (e.g., onto a
 *    second mark in the same photo), or drag any corner handle to resize it.
 *  - Supports 90° left/right rotation and reset without re-uploading.
 *  - Exports the exact selected (and rotated) region from the full-resolution
 *    source image as a lossless PNG Blob for `RawImage.fromBlob()`.
 */

const MIN_SELECTION_PX = 18;
const HANDLE_RADIUS_PX = 8;
const HANDLE_HIT_PX = 16;
const MAX_DISPLAY_W = 520;
const MAX_DISPLAY_H = 380;
const MAX_EXPORT_DIM = 1024;

export class CropEditor {
  /**
   * @param {object} elements
   * @param {HTMLCanvasElement} elements.canvas - interactive preview canvas
   * @param {HTMLCanvasElement} [elements.cropPreviewCanvas] - optional mini preview of active crop
   * @param {Function} [elements.onChange] - called whenever image/crop/rotation changes
   */
  constructor({ canvas, cropPreviewCanvas = null, onChange = null }) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.cropPreviewCanvas = cropPreviewCanvas;
    this.cropPreviewCtx = cropPreviewCanvas ? cropPreviewCanvas.getContext("2d") : null;
    this.onChange = onChange;

    this.sourceBitmap = null;
    this.sourceWidth = 0;
    this.sourceHeight = 0;
    this.rotation = 0; // 0 | 90 | 180 | 270
    this.crop = null; // normalized { x, y, w, h } in rotated display space, or null for full image

    this.displayW = 0;
    this.displayH = 0;
    this.dragState = null;

    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerMove = this._onPointerMove.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);

    this.canvas.style.touchAction = "none";
    this.canvas.addEventListener("pointerdown", this._onPointerDown);
    this.canvas.addEventListener("pointermove", this._onPointerMove);
    this.canvas.addEventListener("pointerup", this._onPointerUp);
    this.canvas.addEventListener("pointercancel", this._onPointerUp);
  }

  hasImage() {
    return Boolean(this.sourceBitmap);
  }

  hasCrop() {
    return Boolean(this.crop);
  }

  getRotatedDimensions() {
    if (!this.sourceBitmap) return { width: 0, height: 0 };
    if (this.rotation === 90 || this.rotation === 270) {
      return { width: this.sourceHeight, height: this.sourceWidth };
    }
    return { width: this.sourceWidth, height: this.sourceHeight };
  }

  /** Suggest cropping when the photo is large or noticeably non-square. */
  shouldSuggestCrop() {
    if (!this.sourceBitmap || this.crop) return false;
    const { width, height } = this.getRotatedDimensions();
    const longest = Math.max(width, height);
    const ratio = longest / Math.max(1, Math.min(width, height));
    return longest >= 900 || ratio >= 1.35;
  }

  async loadBlob(blob) {
    this.clear();
    // createImageBitmap applies EXIF orientation in modern browsers (matching Node Sharp).
    let bitmap;
    if (typeof createImageBitmap === "function") {
      try {
        bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
      } catch {
        bitmap = await createImageBitmap(blob);
      }
    } else {
      bitmap = await loadHtmlImage(blob);
    }

    this.sourceBitmap = bitmap;
    this.sourceWidth = bitmap.width;
    this.sourceHeight = bitmap.height;
    this.rotation = 0;
    this.crop = null;
    this._layoutAndDraw();
    this._notify();
  }

  clear() {
    if (this.sourceBitmap && typeof this.sourceBitmap.close === "function") {
      this.sourceBitmap.close();
    }
    this.sourceBitmap = null;
    this.sourceWidth = 0;
    this.sourceHeight = 0;
    this.rotation = 0;
    this.crop = null;
    this.dragState = null;
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (this.cropPreviewCtx) {
      this.cropPreviewCtx.clearRect(0, 0, this.cropPreviewCanvas.width, this.cropPreviewCanvas.height);
    }
  }

  rotate(deltaDegrees) {
    if (!this.sourceBitmap) return;
    this.rotation = (this.rotation + deltaDegrees + 360) % 360;
    this.crop = null;
    this._layoutAndDraw();
    this._notify();
  }

  resetCrop() {
    if (!this.sourceBitmap) return;
    this.crop = null;
    this._draw();
    this._notify();
  }

  /**
   * Export the active region (full image or cropped sub-region, with rotation)
   * from the original resolution source as a PNG Blob for embedding inference.
   */
  async exportBlob() {
    if (!this.sourceBitmap) {
      throw new Error("no image loaded");
    }
    const { width: rotW, height: rotH } = this.getRotatedDimensions();
    const box = this.crop || { x: 0, y: 0, w: 1, h: 1 };

    const srcX = box.x * rotW;
    const srcY = box.y * rotH;
    const srcW = Math.max(1, box.w * rotW);
    const srcH = Math.max(1, box.h * rotH);

    // Cap exported longest edge to MAX_EXPORT_DIM so 16 MP uploads encode fast
    // while keeping plenty of detail for 512 px preprocessing.
    const scale = Math.min(1, MAX_EXPORT_DIM / Math.max(srcW, srcH));
    const outW = Math.max(1, Math.round(srcW * scale));
    const outH = Math.max(1, Math.round(srcH * scale));

    const outCanvas = document.createElement("canvas");
    outCanvas.width = outW;
    outCanvas.height = outH;
    const outCtx = outCanvas.getContext("2d");

    outCtx.fillStyle = "#ffffff";
    outCtx.fillRect(0, 0, outW, outH);

    outCtx.save();
    outCtx.scale(scale, scale);
    outCtx.translate(-srcX, -srcY);
    this._drawRotatedSource(outCtx, rotW, rotH);
    outCtx.restore();

    return new Promise((resolve, reject) => {
      outCanvas.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error("failed to encode cropped image"));
      }, "image/png");
    });
  }

  // --- internal rendering ---------------------------------------------------

  _layoutAndDraw() {
    const { width: rotW, height: rotH } = this.getRotatedDimensions();
    if (!rotW || !rotH) return;

    const scale = Math.min(1, MAX_DISPLAY_W / rotW, MAX_DISPLAY_H / rotH);
    this.displayW = Math.max(1, Math.round(rotW * scale));
    this.displayH = Math.max(1, Math.round(rotH * scale));

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.canvas.width = Math.round(this.displayW * dpr);
    this.canvas.height = Math.round(this.displayH * dpr);
    this.canvas.style.width = `${this.displayW}px`;
    this.canvas.style.height = `${this.displayH}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    this._draw();
  }

  _drawRotatedSource(ctx, targetW, targetH) {
    ctx.save();
    if (this.rotation === 90) {
      ctx.translate(targetW, 0);
      ctx.rotate(Math.PI / 2);
      ctx.drawImage(this.sourceBitmap, 0, 0, targetH, targetW);
    } else if (this.rotation === 180) {
      ctx.translate(targetW, targetH);
      ctx.rotate(Math.PI);
      ctx.drawImage(this.sourceBitmap, 0, 0, targetW, targetH);
    } else if (this.rotation === 270) {
      ctx.translate(0, targetH);
      ctx.rotate(-Math.PI / 2);
      ctx.drawImage(this.sourceBitmap, 0, 0, targetH, targetW);
    } else {
      ctx.drawImage(this.sourceBitmap, 0, 0, targetW, targetH);
    }
    ctx.restore();
  }

  _draw() {
    if (!this.sourceBitmap) return;
    const ctx = this.ctx;
    const w = this.displayW;
    const h = this.displayH;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#f8f9fa";
    ctx.fillRect(0, 0, w, h);
    this._drawRotatedSource(ctx, w, h);

    if (this.crop) {
      const rx = this.crop.x * w;
      const ry = this.crop.y * h;
      const rw = this.crop.w * w;
      const rh = this.crop.h * h;

      // Dim outside area
      ctx.save();
      ctx.fillStyle = "rgba(0, 0, 0, 0.48)";
      ctx.beginPath();
      ctx.rect(0, 0, w, h);
      ctx.rect(rx, ry, rw, rh);
      ctx.fill("evenodd");

      // Crisp double-contrast selection border
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.strokeStyle = "#0d6efd";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(rx, ry, rw, rh);

      // Corner resize handles
      const corners = [
        [rx, ry],
        [rx + rw, ry],
        [rx, ry + rh],
        [rx + rw, ry + rh],
      ];
      for (const [cx, cy] of corners) {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#0d6efd";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.rect(cx - HANDLE_RADIUS_PX / 2, cy - HANDLE_RADIUS_PX / 2, HANDLE_RADIUS_PX, HANDLE_RADIUS_PX);
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    }

    this._drawCropPreview();
  }

  _drawCropPreview() {
    if (!this.cropPreviewCanvas || !this.cropPreviewCtx || !this.sourceBitmap) return;
    const canvas = this.cropPreviewCanvas;
    const ctx = this.cropPreviewCtx;
    const size = 120;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    canvas.style.width = `${size}px`;
    canvas.style.height = `${size}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, size, size);

    const { width: rotW, height: rotH } = this.getRotatedDimensions();
    const box = this.crop || { x: 0, y: 0, w: 1, h: 1 };
    const srcX = box.x * rotW;
    const srcY = box.y * rotH;
    const srcW = Math.max(1, box.w * rotW);
    const srcH = Math.max(1, box.h * rotH);

    const fit = Math.min(size / srcW, size / srcH);
    const drawW = srcW * fit;
    const drawH = srcH * fit;
    const offsetX = (size - drawW) / 2;
    const offsetY = (size - drawH) / 2;

    ctx.save();
    ctx.beginPath();
    ctx.rect(offsetX, offsetY, drawW, drawH);
    ctx.clip();
    ctx.translate(offsetX, offsetY);
    ctx.scale(fit, fit);
    ctx.translate(-srcX, -srcY);
    this._drawRotatedSource(ctx, rotW, rotH);
    ctx.restore();
  }

  // --- pointer interaction --------------------------------------------------

  _pointerToCanvas(event) {
    const rect = this.canvas.getBoundingClientRect();
    const scaleX = this.displayW / Math.max(1, rect.width);
    const scaleY = this.displayH / Math.max(1, rect.height);
    const x = Math.max(0, Math.min(this.displayW, (event.clientX - rect.left) * scaleX));
    const y = Math.max(0, Math.min(this.displayH, (event.clientY - rect.top) * scaleY));
    return { x, y };
  }

  _hitTest(x, y) {
    if (!this.crop) return { mode: "draw" };
    const rx = this.crop.x * this.displayW;
    const ry = this.crop.y * this.displayH;
    const rw = this.crop.w * this.displayW;
    const rh = this.crop.h * this.displayH;

    const corners = [
      { mode: "nw", cx: rx, cy: ry },
      { mode: "ne", cx: rx + rw, cy: ry },
      { mode: "sw", cx: rx, cy: ry + rh },
      { mode: "se", cx: rx + rw, cy: ry + rh },
    ];
    for (const c of corners) {
      if (Math.hypot(x - c.cx, y - c.cy) <= HANDLE_HIT_PX) {
        return { mode: c.mode };
      }
    }
    if (x >= rx && x <= rx + rw && y >= ry && y <= ry + rh) {
      return { mode: "move" };
    }
    return { mode: "draw" };
  }

  _updateCursor(x, y) {
    const { mode } = this._hitTest(x, y);
    if (mode === "move") this.canvas.style.cursor = "move";
    else if (mode === "nw" || mode === "se") this.canvas.style.cursor = "nwse-resize";
    else if (mode === "ne" || mode === "sw") this.canvas.style.cursor = "nesw-resize";
    else this.canvas.style.cursor = "crosshair";
  }

  _onPointerDown(event) {
    if (!this.sourceBitmap) return;
    if (event.button !== 0 && event.pointerType === "mouse") return;
    event.preventDefault();

    const { x, y } = this._pointerToCanvas(event);
    const { mode } = this._hitTest(x, y);
    this.canvas.setPointerCapture(event.pointerId);

    this.dragState = {
      pointerId: event.pointerId,
      mode,
      startX: x,
      startY: y,
      origCrop: this.crop ? { ...this.crop } : null,
    };
  }

  _onPointerMove(event) {
    if (!this.sourceBitmap) return;
    const { x, y } = this._pointerToCanvas(event);

    if (!this.dragState) {
      this._updateCursor(x, y);
      return;
    }
    event.preventDefault();

    const w = this.displayW;
    const h = this.displayH;
    const { mode, startX, startY, origCrop } = this.dragState;

    if (mode === "draw") {
      const left = Math.min(startX, x);
      const top = Math.min(startY, y);
      const boxW = Math.abs(x - startX);
      const boxH = Math.abs(y - startY);
      if (boxW >= 4 && boxH >= 4) {
        this.crop = { x: left / w, y: top / h, w: boxW / w, h: boxH / h };
        this._draw();
      }
      return;
    }

    if (mode === "move" && origCrop) {
      const dx = (x - startX) / w;
      const dy = (y - startY) / h;
      const nx = Math.max(0, Math.min(1 - origCrop.w, origCrop.x + dx));
      const ny = Math.max(0, Math.min(1 - origCrop.h, origCrop.y + dy));
      this.crop = { x: nx, y: ny, w: origCrop.w, h: origCrop.h };
      this._draw();
      return;
    }

    if (origCrop) {
      let left = origCrop.x * w;
      let top = origCrop.y * h;
      let right = (origCrop.x + origCrop.w) * w;
      let bottom = (origCrop.y + origCrop.h) * h;

      if (mode === "nw" || mode === "sw") left = Math.min(x, right - MIN_SELECTION_PX);
      if (mode === "ne" || mode === "se") right = Math.max(x, left + MIN_SELECTION_PX);
      if (mode === "nw" || mode === "ne") top = Math.min(y, bottom - MIN_SELECTION_PX);
      if (mode === "sw" || mode === "se") bottom = Math.max(y, top + MIN_SELECTION_PX);

      left = Math.max(0, left);
      top = Math.max(0, top);
      right = Math.min(w, right);
      bottom = Math.min(h, bottom);

      this.crop = { x: left / w, y: top / h, w: (right - left) / w, h: (bottom - top) / h };
      this._draw();
    }
  }

  _onPointerUp(event) {
    if (!this.dragState) return;
    if (this.canvas.hasPointerCapture(event.pointerId)) {
      this.canvas.releasePointerCapture(event.pointerId);
    }

    const { mode, origCrop } = this.dragState;
    this.dragState = null;

    // Guard against accidental tiny clicks when starting a new selection.
    if (mode === "draw" && this.crop) {
      const boxW = this.crop.w * this.displayW;
      const boxH = this.crop.h * this.displayH;
      if (boxW < MIN_SELECTION_PX || boxH < MIN_SELECTION_PX) {
        this.crop = origCrop;
        this._draw();
        return;
      }
    }

    this._draw();
    this._notify();
  }

  _notify() {
    if (this.onChange) {
      this.onChange({
        hasImage: this.hasImage(),
        hasCrop: this.hasCrop(),
        rotation: this.rotation,
        suggestCrop: this.shouldSuggestCrop(),
      });
    }
  }
}

function loadHtmlImage(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("could not decode image"));
    };
    img.src = url;
  });
}
