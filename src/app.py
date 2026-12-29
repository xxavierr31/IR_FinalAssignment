"""Editorial monochrome Gradio UI for CS419 Interactive Multimodal Image Search.

Features:
- P0: Text, Image, and Image + Text modes with single-row segmented pill switcher,
      Google-style same-row search bar, centered upload area, and modality slider;
      opt-in Refine Results mode with thumbs-up / thumbs-down voting (Relevant /
      Not Relevant / Remove Judgment) and cumulative Rocchio refinement; Reset.
- P1: Slide-in / slide-out "Help improve your engine" MMR side panel (6 diverse
      candidates from ranks 11-60); Saved Collection tab (independent of judgments,
      preserved across resets); one-click Use as Reference.
- Pure neutral ink-and-paper aesthetic (no purple AI defaults, no emojis).
"""

from __future__ import annotations

import argparse
import base64
import html
import tempfile
import threading
import uuid
from pathlib import Path

import gradio as gr
from PIL import Image

from config import (
    MODEL_CONFIG,
    NLVR2_EXPECTED_MIN_COUNT,
    PROJECT_ROOT,
    RETRIEVAL_CONFIG,
    get_asset_root,
    get_cache_dir,
    get_data_dir,
)
from src.dataset import ensure_gallery_dataset
from src.encoder import CLIPEncoder
from src.retrieval import GalleryIndex, SearchResult
from src.session import SearchSession

MODE_TEXT = "Text"
MODE_IMAGE = "Image"
MODE_COMPOSED = "Image + Text"

ICONS_DIR = Path(__file__).resolve().parent / "icons"
PASTE_DIR = Path(tempfile.gettempdir()) / "cs419_pasted"

# Client-side clipboard paste + fast 640px JPEG compression (avoids Gradio 6's broken
# clipboard preview state AND avoids uploading 15 MB raw Retina PNGs over gradio.live)
PASTE_CLIPBOARD_JS = """
async () => {
  const readClipboardImage = async () => {
    window.focus();
    if (!document.hasFocus()) {
      await new Promise(r => setTimeout(r, 80));
      window.focus();
    }
    const items = await navigator.clipboard.read();
    for (const item of items) {
      const imgType = item.types.find(t => t.startsWith("image/"));
      if (imgType) {
        return await item.getType(imgType);
      }
    }
    return null;
  };
  try {
    if (!navigator.clipboard || !navigator.clipboard.read) {
      return ["ERR:Clipboard image paste is not supported in this browser. Drag or upload an image instead."];
    }
    let blob = null;
    try {
      blob = await readClipboardImage();
    } catch (firstErr) {
      window.focus();
      await new Promise(r => setTimeout(r, 120));
      blob = await readClipboardImage();
    }
    if (!blob) {
      return ["ERR:No image found in your clipboard. Copy an image first, then click Paste."];
    }
    const bmp = await createImageBitmap(blob);
    const maxSide = 640;
    const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
    const w = Math.max(1, Math.round(bmp.width * scale));
    const h = Math.max(1, Math.round(bmp.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bmp, 0, 0, w, h);
    bmp.close();
    return [canvas.toDataURL("image/jpeg", 0.88)];
  } catch (err) {
    return ["ERR:" + (err && err.message ? err.message : String(err))];
  }
}
"""

# Explicit-color inline SVGs (immune to Gradio prose/theme specificity)
SVG_THUMBS_UP_ON = (
    '<svg style="width:17px;height:17px;flex-shrink:0;" viewBox="0 0 24 24" '
    'fill="#16a34a" stroke="#16a34a" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/></svg>'
)
SVG_THUMBS_UP_OFF = (
    '<svg class="cs-svg-off" style="width:17px;height:17px;flex-shrink:0;" viewBox="0 0 24 24" '
    'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/></svg>'
)
SVG_THUMBS_DOWN_ON = (
    '<svg style="width:17px;height:17px;flex-shrink:0;" viewBox="0 0 24 24" '
    'fill="#dc2626" stroke="#dc2626" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/></svg>'
)
SVG_THUMBS_DOWN_OFF = (
    '<svg class="cs-svg-off" style="width:17px;height:17px;flex-shrink:0;" viewBox="0 0 24 24" '
    'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/></svg>'
)
SVG_BOOKMARK_ON = (
    '<svg style="width:17px;height:17px;flex-shrink:0;" viewBox="0 0 24 24" '
    'fill="#d97706" stroke="#d97706" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>'
)
SVG_BOOKMARK_OFF = (
    '<svg class="cs-svg-off" style="width:17px;height:17px;flex-shrink:0;" viewBox="0 0 24 24" '
    'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>'
)

APP_THEME = gr.themes.Monochrome(
    radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "-apple-system", "sans-serif"],
).set(
    body_background_fill="#fafafa",
    body_background_fill_dark="#0b0f19",
    body_text_color="#111827",
    body_text_color_dark="#f3f4f6",
    body_text_color_subdued="#6b7280",
    body_text_color_subdued_dark="#9ca3af",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#111827",
    background_fill_secondary="#f9fafb",
    background_fill_secondary_dark="#1f2937",
    border_color_primary="#e5e7eb",
    border_color_primary_dark="#374151",
    block_background_fill="#ffffff",
    block_background_fill_dark="#111827",
    block_border_color="#e5e7eb",
    block_border_color_dark="#263042",
    block_info_text_color="#6b7280",
    block_info_text_color_dark="#9ca3af",
    block_border_width="1px",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_border_width="0px",
    block_label_text_color="#4b5563",
    block_label_text_color_dark="#9ca3af",
    block_label_text_size="12px",
    block_label_text_weight="600",
    block_shadow="none",
    block_shadow_dark="none",
    shadow_drop="none",
    shadow_drop_lg="none",
    shadow_inset="none",
    shadow_spread="0px",
    shadow_spread_dark="0px",
    button_primary_background_fill="#111827",
    button_primary_background_fill_dark="#f9fafb",
    button_primary_background_fill_hover="#1f2937",
    button_primary_background_fill_hover_dark="#e5e7eb",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#111827",
    button_primary_border_color="#111827",
    button_primary_border_color_dark="#f9fafb",
    button_primary_shadow="none",
    button_primary_shadow_hover="none",
    button_primary_shadow_active="none",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_dark="#111827",
    button_secondary_background_fill_hover="#f3f4f6",
    button_secondary_background_fill_hover_dark="#1f2937",
    button_secondary_text_color="#111827",
    button_secondary_text_color_dark="#f3f4f6",
    button_secondary_border_color="#d1d5db",
    button_secondary_border_color_dark="#374151",
    button_secondary_shadow="none",
    button_secondary_shadow_hover="none",
    button_secondary_shadow_active="none",
    input_background_fill="#ffffff",
    input_background_fill_dark="#111827",
    input_border_color="#d1d5db",
    input_border_color_dark="#374151",
    input_border_color_focus="#111827",
    input_border_color_focus_dark="#f9fafb",
    input_shadow="none",
    input_shadow_focus="none",
    slider_color="#111827",
    slider_color_dark="#f9fafb",
)

APP_CSS = """
@keyframes csFadeIn {
  from { opacity: 0; transform: translateY(4px); }
  to   { opacity: 1; transform: translateY(0); }
}

@keyframes csSlideInRight {
  from { opacity: 0; transform: translateX(18px); }
  to   { opacity: 1; transform: translateX(0); }
}

@keyframes csShimmer {
  0%   { background-position: -200% 0; }
  100% { background-position: 200% 0; }
}

/* Shimmer skeleton grid shown immediately while a new search or refinement loads */
.cs-skeleton-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 10px;
  width: 100%;
  animation: csFadeIn 0.14s ease-out;
}
.cs-skeleton-tile {
  aspect-ratio: 1 / 1;
  border-radius: 10px;
  background: linear-gradient(90deg, #eceef1 25%, #f6f7f9 50%, #eceef1 75%);
  background-size: 200% 100%;
  animation: csShimmer 1.3s ease-in-out infinite;
}
.dark .cs-skeleton-tile {
  background: linear-gradient(90deg, #161d2c 25%, #1f293d 50%, #161d2c 75%);
  background-size: 200% 100%;
}
.cs-skeleton-wrap {
  padding: 0 !important;
  margin: 0 !important;
  border: none !important;
  background: transparent !important;
}

html {
  scrollbar-gutter: stable;
}

/* Hide Gradio footer clutter */
footer { display: none !important; }

.gradio-container {
  width: 100% !important;
  max-width: 1320px !important;
  margin: 0 auto !important;
  padding: 20px 24px 200px 24px !important;
  box-sizing: border-box !important;
  overflow: visible !important;
}

/* Lock top-level layout and tabs to identical full width so switching tabs never jumps */
.gradio-container .main,
.gradio-container .wrap,
.tabs,
.tabs > .tab-nav,
.tabitem {
  width: 100% !important;
  max-width: 100% !important;
  box-sizing: border-box !important;
  overflow: visible !important;
}

/* Editorial brand header */
.cs-brand {
  text-align: center;
  padding: 6px 0 8px 0;
}
.cs-brand-title {
  font-size: 1.85rem;
  font-weight: 600;
  letter-spacing: -0.035em;
  color: #111827;
  margin: 0;
}
.cs-brand-sub {
  font-size: 0.82rem;
  color: #6b7280;
  margin-top: 4px;
  letter-spacing: 0.01em;
}
.dark .cs-brand-title { color: #f9fafb; }
.dark .cs-brand-sub   { color: #9ca3af; }

/* Clean underline top tabs */
.tabs > .tab-nav {
  justify-content: center !important;
  border-bottom: 1px solid #e5e7eb !important;
  gap: 16px !important;
  margin-bottom: 18px !important;
}
.tabs > .tab-nav button {
  font-size: 0.88rem !important;
  font-weight: 500 !important;
  padding: 8px 6px !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  background: transparent !important;
  color: #6b7280 !important;
  transition: color 0.16s ease, border-color 0.16s ease !important;
}
.tabs > .tab-nav button:hover {
  color: #111827 !important;
}
.tabs > .tab-nav button.selected {
  color: #111827 !important;
  border-bottom: 2px solid #111827 !important;
  font-weight: 600 !important;
}
.dark .tabs > .tab-nav { border-bottom-color: #374151 !important; }
.dark .tabs > .tab-nav button { color: #9ca3af !important; }
.dark .tabs > .tab-nav button:hover { color: #f9fafb !important; }
.dark .tabs > .tab-nav button.selected { color: #f9fafb !important; border-bottom-color: #f9fafb !important; }

/* Centered Google-style search stage */
.cs-search-stage {
  max-width: 720px !important;
  margin: 0 auto 20px auto !important;
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
}

/* Single-row segmented mode switcher (NEVER wraps) */
.cs-mode-bar {
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  justify-content: center !important;
  align-items: center !important;
  width: fit-content !important;
  max-width: 100% !important;
  margin: 0 auto 14px auto !important;
  padding: 4px !important;
  border-radius: 999px !important;
  background: #f3f4f6 !important;
  border: 1px solid #e5e7eb !important;
  gap: 4px !important;
}
.dark .cs-mode-bar {
  background: #1f2937 !important;
  border-color: #374151 !important;
}
.cs-mode-bar > * {
  flex: 0 0 auto !important;
  min-width: 0 !important;
  width: auto !important;
}
.cs-mode-bar button {
  border-radius: 999px !important;
  font-size: 0.83rem !important;
  font-weight: 500 !important;
  min-width: 96px !important;
  width: auto !important;
  height: 34px !important;
  padding: 0 18px !important;
  border: none !important;
  box-shadow: none !important;
  white-space: nowrap !important;
  transition: background-color 0.16s ease, color 0.16s ease !important;
}
.cs-mode-bar button.secondary {
  background: transparent !important;
  color: #4b5563 !important;
}
.cs-mode-bar button.secondary:hover {
  background: rgba(17, 24, 39, 0.06) !important;
  color: #111827 !important;
}
.dark .cs-mode-bar button.secondary { color: #9ca3af !important; }

/* Strip Gradio's default glowy box-shadows & focus rings on all buttons & inputs */
button,
button.primary,
button.secondary,
button:hover,
button:focus,
button:focus-visible,
textarea,
input[type="text"],
textarea:focus,
input[type="text"]:focus,
.gr-box,
.gr-input,
.input-container {
  box-shadow: none !important;
  outline: none !important;
}

/* Single-row search input + Search button */
.cs-query-row {
  flex-wrap: nowrap !important;
  align-items: center !important;
  gap: 8px !important;
}
.cs-query-row > *:first-child {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}
.cs-query-row > *:last-child {
  flex: 0 0 auto !important;
  min-width: 0 !important;
  width: auto !important;
}
/* Remove Gradio's outer rectangular wrapper frame around the pill search input */
.cs-query-row > *:first-child,
.cs-query-row > *:first-child > *,
.cs-query-row .form,
.cs-query-row .block,
.cs-query-row .wrap,
.cs-query-row label,
.cs-query-row .input-container,
.cs-query-row .container {
  border: none !important;
  outline: none !important;
  background: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
  border-radius: 999px !important;
}
.cs-query-row textarea,
.cs-query-row input[type="text"] {
  border-radius: 999px !important;
  border: 1px solid #d1d5db !important;
  background: #ffffff !important;
  color: #111827 !important;
  caret-color: #111827 !important;
  padding: 11px 20px !important;
  font-size: 0.94rem !important;
  height: 46px !important;
  line-height: 22px !important;
  white-space: nowrap !important;
  overflow: hidden !important;
  resize: none !important;
  box-shadow: none !important;
  transition: border-color 0.15s ease !important;
}
.cs-query-row textarea::placeholder,
.cs-query-row input[type="text"]::placeholder {
  color: #6b7280 !important;
}
.cs-query-row textarea:focus,
.cs-query-row input[type="text"]:focus {
  border-color: #111827 !important;
  box-shadow: none !important;
}
.dark .cs-query-row textarea,
.dark .cs-query-row input[type="text"] {
  background: #111827 !important;
  color: #f9fafb !important;
  caret-color: #f9fafb !important;
  border-color: #374151 !important;
}
.dark .cs-query-row textarea::placeholder,
.dark .cs-query-row input[type="text"]::placeholder {
  color: #9ca3af !important;
}
.dark .cs-query-row textarea:focus,
.dark .cs-query-row input[type="text"]:focus {
  border-color: #f9fafb !important;
}
/* Ensure search icon & dark-mode primary/secondary button icons stay high-contrast */
.dark .cs-search-btn img,
.dark .cs-img-search-wrap button.primary img {
  filter: brightness(0) !important;
}
.dark .cs-toolbar button.secondary img,
.dark .cs-inspector button.secondary img[src*="reference.svg"],
.dark .cs-inspector button.secondary img[src*="maximize.svg"],
.dark .cs-inspector button.secondary img[src*="remove.svg"],
.dark .cs-upload-stage button.secondary img[src*="clipboard.svg"],
.dark .cs-refine-bar button.secondary img[src*="compass.svg"],
.dark .cs-refine-bar button.secondary img[src*="reset.svg"] {
  filter: brightness(0) invert(0.92) !important;
}
.dark .cs-toolbar button.primary img,
.dark .cs-refine-bar button.primary img {
  filter: brightness(0) !important;
}
.dark .cs-mode-bar button.secondary:hover {
  background: rgba(255, 255, 255, 0.08) !important;
  color: #f9fafb !important;
}
.cs-search-btn {
  border-radius: 999px !important;
  height: 46px !important;
  padding: 0 22px !important;
  min-width: 116px !important;
  font-size: 0.88rem !important;
  font-weight: 500 !important;
  white-space: nowrap !important;
}

/* Centered image upload box — clean, spacious, zero overlaps */
.cs-upload-stage {
  max-width: 560px !important;
  margin: 16px auto 0 auto !important;
  padding: 20px 22px !important;
  gap: 14px !important;
  border-radius: 14px !important;
  border: 1px solid #e5e7eb !important;
  background: #ffffff !important;
  animation: csFadeIn 0.18s ease-out;
}
.dark .cs-upload-stage {
  background: #111827 !important;
  border-color: #374151 !important;
}
.cs-upload-stage .image-container,
.cs-upload-stage .upload-container {
  padding: 12px !important;
}
.cs-upload-stage .upload-container button,
.cs-upload-stage .upload-container .wrap {
  font-size: 0.82rem !important;
  line-height: 1.85 !important;
  gap: 4px !important;
}
.cs-upload-stage .upload-container span {
  font-size: 0.82rem !important;
  line-height: 1.85 !important;
}
.cs-upload-stage .upload-container .or {
  margin: 2px 0 !important;
}
.cs-upload-stage .upload-container svg {
  width: 24px !important;
  height: 24px !important;
  margin-bottom: 8px !important;
}
.cs-upload-stage label > span,
.cs-upload-stage .label-wrap span {
  font-size: 0.80rem !important;
}
.cs-upload-stage .info {
  font-size: 0.75rem !important;
  line-height: 1.4 !important;
}
.cs-upload-footer {
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  gap: 6px !important;
  margin-top: -6px !important;
}
.cs-upload-footer > * {
  width: 100% !important;
  flex: 0 0 auto !important;
  min-width: 0 !important;
}
.cs-upload-actions {
  display: flex !important;
  justify-content: center !important;
  align-items: center !important;
  gap: 8px !important;
  flex-wrap: wrap !important;
}
.cs-upload-actions > * {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
}
.cs-upload-note {
  font-size: 0.76rem;
  color: #6b7280;
  line-height: 1.45;
  text-align: center;
}
.dark .cs-upload-note {
  color: #9ca3af;
}
.cs-img-search-wrap {
  display: flex !important;
  justify-content: center !important;
  margin-top: 10px !important;
}
.cs-img-search-wrap button {
  border-radius: 999px !important;
  height: 36px !important;
  padding: 0 18px !important;
  width: auto !important;
  min-width: 148px !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  margin: 0 auto !important;
}

.cs-hidden-style {
  height: 0 !important;
  min-height: 0 !important;
  padding: 0 !important;
  margin: 0 !important;
  border: none !important;
  overflow: hidden !important;
}

/* Crisp, proportional button icons (NEVER touch gallery .thumbnail-item photos!) */
button.primary > img,
button.secondary > img,
button.sm > img,
button.lg > img {
  width: 14px !important;
  height: 14px !important;
}
button.cs-icon-btn {
  width: 36px !important;
  min-width: 36px !important;
  max-width: 36px !important;
  height: 34px !important;
  min-height: 34px !important;
  padding: 0 !important;
  border-radius: 9px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
}
button.cs-icon-btn > img {
  width: 16px !important;
  height: 16px !important;
  margin: 0 !important;
  filter: grayscale(1) brightness(0.75) opacity(0.72) !important;
  transition: filter 0.15s ease, transform 0.15s ease !important;
}
.dark button.cs-icon-btn > img {
  filter: grayscale(1) brightness(1.8) opacity(0.55) !important;
}
button.cs-icon-btn:hover > img {
  filter: grayscale(0) opacity(0.95) !important;
  transform: scale(1.08);
}

/* Compact non-stretching buttons */
.cs-compact-btn {
  height: 34px !important;
  min-height: 34px !important;
  padding: 0 14px !important;
  min-width: 0 !important;
  width: auto !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  white-space: nowrap !important;
}

/* Single-row button strips (never wrap) */
.cs-btn-row {
  flex-wrap: nowrap !important;
  align-items: center !important;
  gap: 8px !important;
}
.cs-btn-row > * {
  flex: 0 0 auto !important;
  min-width: 0 !important;
  width: auto !important;
}

/* Results toolbar */
.cs-toolbar {
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: space-between !important;
  padding: 10px 14px !important;
  border-radius: 12px !important;
  border: 1px solid #e5e7eb !important;
  background: #ffffff !important;
  margin-bottom: 12px !important;
  gap: 12px !important;
  animation: csFadeIn 0.16s ease-out;
}
.dark .cs-toolbar {
  background: #111827 !important;
  border-color: #374151 !important;
}
.cs-toolbar > *:first-child {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}
.cs-toolbar > *:last-child {
  flex: 0 0 auto !important;
  min-width: 0 !important;
  width: auto !important;
}
.cs-summary-line {
  font-size: 0.88rem;
  font-weight: 500;
  color: #111827;
}
.cs-summary-muted {
  color: #6b7280;
  font-size: 0.82rem;
  font-weight: 400;
  margin-left: 8px;
}
.dark .cs-summary-line { color: #f9fafb; }
.dark .cs-summary-muted { color: #9ca3af; }

/* Refine voting bar — stays sticky near top while scrolling through 35 results */
.cs-refine-bar {
  position: sticky !important;
  top: 10px !important;
  z-index: 400 !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: space-between !important;
  padding: 10px 14px !important;
  border-radius: 12px !important;
  border: 1px solid #d1d5db !important;
  background: rgba(249, 250, 251, 0.94) !important;
  backdrop-filter: blur(8px) !important;
  box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06) !important;
  margin-bottom: 12px !important;
  gap: 12px !important;
  animation: csFadeIn 0.18s ease-out;
}
.dark .cs-refine-bar {
  background: rgba(17, 24, 39, 0.92) !important;
  border-color: #374151 !important;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35) !important;
}
.cs-refine-bar > *:first-child {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}
.cs-refine-bar > *:last-child {
  flex: 0 0 auto !important;
  min-width: 0 !important;
  width: auto !important;
}

/* Fixed SVG icon status strip */
.cs-icon-strip {
  display: inline-flex;
  align-items: center;
  gap: 14px;
  font-size: 0.84rem;
  font-weight: 500;
  color: #111827;
  font-variant-numeric: tabular-nums;
}
.dark .cs-icon-strip {
  color: #f9fafb;
}
.cs-svg-off {
  color: #64748b;
}
.dark .cs-svg-off {
  color: #94a3b8;
}
.cs-icon-slot {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

@keyframes csSlideUpDock {
  from { opacity: 0; transform: translate(-50%, 16px); }
  to   { opacity: 1; transform: translate(-50%, 0); }
}

/* Selected photo inspector — frozen floating bottom dock while scrolling */
.cs-inspector {
  position: fixed !important;
  bottom: 18px !important;
  left: 50% !important;
  transform: translateX(-50%) !important;
  width: min(980px, calc(100vw - 40px)) !important;
  z-index: 500 !important;
  padding: 12px 16px !important;
  border-radius: 16px !important;
  border: 1px solid #d1d5db !important;
  background: rgba(255, 255, 255, 0.96) !important;
  backdrop-filter: blur(12px) !important;
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.16) !important;
  margin: 0 !important;
  animation: csSlideUpDock 0.18s cubic-bezier(0.22, 1, 0.36, 1) !important;
}
.dark .cs-inspector {
  background: rgba(17, 24, 39, 0.95) !important;
  border-color: #374151 !important;
  box-shadow: 0 14px 40px rgba(0, 0, 0, 0.55) !important;
}
.cs-inspector-row {
  align-items: center !important;
  flex-wrap: nowrap !important;
  gap: 16px !important;
}
.cs-inspector-thumb-col {
  flex: 0 0 156px !important;
  min-width: 156px !important;
  max-width: 156px !important;
}
.cs-preview-img {
  border: none !important;
  background: transparent !important;
  padding: 0 !important;
}
.cs-preview-img .icon-button-wrapper,
.cs-preview-img .image-buttons,
.cs-gallery .icon-button-wrapper {
  display: none !important;
}
.cs-preview-img img {
  border-radius: 10px !important;
  object-fit: cover !important;
}
.cs-meta-clean {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 2px 0 10px 0;
  margin: 0;
}
.cs-inspector .html-container,
.cs-inspector .prose,
.cs-inspector .block:has(.cs-meta-clean) {
  padding: 0 !important;
  margin: 0 !important;
  border: none !important;
  background: transparent !important;
}

/* Fullscreen image zoom lightbox */
.cs-lightbox {
  position: fixed !important;
  inset: 0 !important;
  z-index: 1200 !important;
  background: rgba(17, 24, 39, 0.48) !important;
  backdrop-filter: blur(6px) !important;
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  justify-content: center !important;
  padding: 28px !important;
  margin: 0 !important;
  border: none !important;
  border-radius: 0 !important;
  animation: csFadeIn 0.16s ease-out !important;
}
.dark .cs-lightbox {
  background: rgba(9, 13, 22, 0.85) !important;
}
.cs-lightbox-inner {
  width: min(1040px, 92vw) !important;
  max-height: 92vh !important;
  padding: 16px !important;
  border-radius: 16px !important;
  background: #ffffff !important;
  border: 1px solid #e5e7eb !important;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.18) !important;
}
.dark .cs-lightbox-inner {
  background: #111827 !important;
  border-color: #263042 !important;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55) !important;
}
.cs-lightbox-bar {
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 12px !important;
  margin-bottom: 10px !important;
}
.cs-lightbox-bar > *:first-child {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}
.cs-lightbox-bar > *:last-child {
  flex: 0 0 auto !important;
  min-width: 0 !important;
  width: auto !important;
}
.cs-lightbox-caption {
  color: #111827;
  font-size: 0.90rem;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
}
.dark .cs-lightbox-caption {
  color: #f9fafb;
}
.cs-lightbox-img {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}
.cs-lightbox-img .icon-button-wrapper,
.cs-lightbox-img .image-buttons {
  display: none !important;
}
.cs-lightbox-img img {
  max-height: 76vh !important;
  width: auto !important;
  margin: 0 auto !important;
  object-fit: contain !important;
  border-radius: 10px !important;
}
.cs-meta-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.cs-meta-title {
  font-size: 0.94rem;
  font-weight: 600;
  color: #111827;
  font-variant-numeric: tabular-nums;
}
.dark .cs-meta-title { color: #f9fafb; }
.cs-meta-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 20px;
  font-size: 0.84rem;
  font-variant-numeric: tabular-nums;
}
.cs-meta-label {
  color: #6b7280;
  margin-right: 5px;
}
.dark .cs-meta-label { color: #9ca3af; }
.cs-meta-value {
  font-weight: 600;
  color: #111827;
}
.dark .cs-meta-value { color: #f9fafb; }

/* Slide-in overlay drawer ("Broader Matches") — edge-to-edge sticky header & footer */
.cs-side-panel {
  position: fixed !important;
  top: 0 !important;
  right: 0 !important;
  bottom: 0 !important;
  width: min(440px, 92vw) !important;
  height: 100dvh !important;
  max-height: 100dvh !important;
  display: block !important;
  overflow-y: auto !important;
  overflow-x: hidden !important;
  overscroll-behavior: contain !important;
  -webkit-overflow-scrolling: touch !important;
  z-index: 999 !important;
  padding: 0 !important;
  border-radius: 0 !important;
  border: none !important;
  border-left: 1px solid #e5e7eb !important;
  background: #ffffff !important;
  box-shadow: -12px 0 36px rgba(0, 0, 0, 0.14) !important;
  animation: csSlideInRight 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
}
.cs-side-sticky-head {
  position: sticky !important;
  top: 0 !important;
  z-index: 12 !important;
  width: 100% !important;
  box-sizing: border-box !important;
  padding: 14px 18px 10px 18px !important;
  margin: 0 !important;
  gap: 4px !important;
  background: #ffffff !important;
  border-bottom: 1px solid #e5e7eb !important;
}
.dark .cs-side-sticky-head {
  background: #111827 !important;
  border-bottom-color: #263042 !important;
}
.cs-side-scroll {
  width: 100% !important;
  box-sizing: border-box !important;
  padding: 10px 18px 12px 18px !important;
  margin: 0 !important;
  gap: 8px !important;
  overflow: visible !important;
}
.cs-load-more-wrap {
  display: flex !important;
  justify-content: center !important;
  margin-top: 12px !important;
  margin-bottom: 8px !important;
}
.dark .cs-side-panel {
  background: #111827 !important;
  border-left-color: #263042 !important;
  box-shadow: -12px 0 36px rgba(0, 0, 0, 0.45) !important;
}
.cs-side-footer {
  position: sticky !important;
  bottom: 0 !important;
  z-index: 12 !important;
  width: 100% !important;
  box-sizing: border-box !important;
  margin: 0 !important;
  padding: 12px 18px 16px 18px !important;
  background: #ffffff !important;
  border-top: 1px solid #e5e7eb !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 10px !important;
}
.dark .cs-side-footer {
  background: #111827 !important;
  border-top-color: #263042 !important;
}
.cs-side-footer > *:first-child {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}
.cs-side-footer > *:last-child {
  flex: 0 0 auto !important;
  min-width: 0 !important;
  width: auto !important;
}
.cs-side-header {
  flex: 0 0 auto !important;
  flex-wrap: nowrap !important;
  align-items: flex-start !important;
  justify-content: space-between !important;
  gap: 10px !important;
  margin-bottom: 2px !important;
  padding-bottom: 0 !important;
}
.cs-side-header > *:first-child {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}
.cs-side-header > *:last-child {
  flex: 0 0 auto !important;
  min-width: 0 !important;
  width: auto !important;
}
.cs-side-title {
  font-size: 0.96rem;
  font-weight: 600;
  color: #111827;
  margin: 0;
}
.dark .cs-side-title { color: #f9fafb; }
.cs-side-sub {
  font-size: 0.79rem;
  color: #6b7280;
  margin-top: 2px;
  margin-bottom: 0;
  line-height: 1.38;
}
.dark .cs-side-sub { color: #9ca3af; }

/* Compact collapsed bar for Image / Image + Text after a search finishes */
.cs-compact-query-bar {
  max-width: 720px !important;
  margin: 8px auto 0 auto !important;
  padding: 8px 14px !important;
  border-radius: 12px !important;
  border: 1px solid #e5e7eb !important;
  background: #ffffff !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 12px !important;
  animation: csFadeIn 0.16s ease-out;
}
.dark .cs-compact-query-bar {
  background: #111827 !important;
  border-color: #263042 !important;
}
.cs-compact-query-bar > *:first-child {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}
.cs-compact-query-bar > *:last-child {
  flex: 0 0 auto !important;
  min-width: 0 !important;
  width: auto !important;
}
.cs-compact-summary {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-size: 0.83rem;
  color: #374151;
}
.dark .cs-compact-summary {
  color: #d1d5db;
}
.cs-compact-thumb {
  width: 30px;
  height: 30px;
  border-radius: 6px;
  object-fit: cover;
  border: 1px solid rgba(0, 0, 0, 0.1);
  flex-shrink: 0;
}
.dark .cs-compact-thumb {
  border-color: rgba(255, 255, 255, 0.14);
}
.cs-side-panel .grid-wrap,
.cs-gallery .grid-wrap {
  max-height: none !important;
  overflow: visible !important;
}

/* Gallery grid polish */
.cs-gallery {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}
.cs-gallery .thumbnail-item {
  border-radius: 10px !important;
  overflow: hidden !important;
  border: 1px solid rgba(0, 0, 0, 0.06) !important;
  transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1),
              box-shadow 0.2s ease !important;
}
.dark .cs-gallery .thumbnail-item {
  border-color: rgba(255, 255, 255, 0.08) !important;
}
.cs-gallery .thumbnail-item:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 20px rgba(0, 0, 0, 0.12) !important;
  z-index: 2;
}
.cs-gallery .caption-label {
  background: rgba(17, 24, 39, 0.74) !important;
  color: #ffffff !important;
  font-size: 0.72rem !important;
  font-weight: 500 !important;
  font-variant-numeric: tabular-nums !important;
  padding: 2px 7px !important;
  border-radius: 6px !important;
  backdrop-filter: blur(4px);
}

/* Invert dark button icons automatically when toggle button is active (primary dark bg in light mode) */
.cs-toolbar button.primary img,
.cs-refine-bar button.primary img {
  filter: brightness(0) invert(1) !important;
}
.dark .cs-toolbar button.primary img,
.dark .cs-refine-bar button.primary img {
  filter: brightness(0) !important;
}

/* Keep Saved Collection thumbnails consistent size even with 1-2 saved photos */
.cs-saved-gallery .grid-container {
  grid-template-columns: repeat(5, minmax(0, 1fr)) !important;
}
.cs-saved-gallery .thumbnail-item {
  aspect-ratio: 1 / 1 !important;
}

button.primary, button.secondary {
  transition: transform 0.12s ease, background-color 0.15s ease, border-color 0.15s ease !important;
}
button.primary:active, button.secondary:active {
  transform: scale(0.98) !important;
}

/* Suppress Gradio's per-component loading overlays/dimmers without intercepting clicks */
.pending,
.generating {
  opacity: 1 !important;
}
.progress-bar-wrap,
.eta-bar,
.meta-text,
.meta-text-center {
  display: none !important;
  pointer-events: none !important;
}

/* Calm empty state */
.cs-empty {
  text-align: center;
  padding: 40px 20px;
  border-radius: 14px;
  border: 1px dashed #d1d5db;
  color: #6b7280;
  font-size: 0.88rem;
}
.dark .cs-empty {
  border-color: #374151;
  color: #9ca3af;
}
"""


class SearchEngineService:
    """Thread-safe shared read-only inference & index service."""

    def __init__(
        self,
        encoder: CLIPEncoder,
        gallery: GalleryIndex,
    ) -> None:
        self.encoder = encoder
        self.gallery = gallery
        self._encode_lock = threading.Lock()

    def encode_text(self, text: str, normalize: bool = True):
        with self._encode_lock:
            return self.encoder.encode_text(text, normalize=normalize)

    def encode_image(self, image: Image.Image | str | Path, normalize: bool = True):
        with self._encode_lock:
            return self.encoder.encode_image(image, normalize=normalize)


def _icon(name: str) -> str:
    return str(ICONS_DIR / f"{name}.svg")


def _ensure_session(session: SearchSession | None) -> SearchSession:
    return session if session is not None else SearchSession()


def _gallery_items(
    results: list[SearchResult],
    gallery: GalleryIndex,
    prefix: str,
) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for idx, res in enumerate(results, 1):
        img_path = gallery.get_image_path(res.image_id)
        items.append((str(img_path), f"{prefix}{idx} · {res.score:.3f}"))
    return items


def _bookmark_gallery_items(
    gallery: GalleryIndex,
    session: SearchSession,
) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for idx, img_id in enumerate(session.bookmarks, 1):
        if gallery.has_image(img_id):
            img_path = gallery.get_image_path(img_id)
            items.append((str(img_path), f"#{idx} · {img_id}"))
    return items


def _bookmark_gallery_update(gallery: GalleryIndex, session: SearchSession):
    items = _bookmark_gallery_items(gallery, session)
    return gr.update(value=items, visible=len(items) > 0)


def _toolbar_summary_html(session: SearchSession) -> str:
    if session.q0 is None:
        return ""
    mode_desc = {
        "text": f'Results for "{html.escape(session.query_text)}"',
        "image": "Visual similarity results",
        "composed": f"Composed results (balance {session.lam:.2f})",
    }.get(session.query_mode, "Search results")
    round_str = f"Round {session.round_num}" if session.round_num > 0 else "Initial search"
    return (
        f'<div class="cs-summary-line">{mode_desc}'
        f'<span class="cs-summary-muted">{len(session.main_results)} results · {round_str}</span>'
        f"</div>"
    )


def _refine_status_html(session: SearchSession) -> str:
    pos_cnt, neg_cnt = session.judgment_counts()
    up_svg = SVG_THUMBS_UP_ON if pos_cnt > 0 else SVG_THUMBS_UP_OFF
    dn_svg = SVG_THUMBS_DOWN_ON if neg_cnt > 0 else SVG_THUMBS_DOWN_OFF
    if session.query_mode == "text" and session.query_text:
        q_label = f'Refining "{html.escape(session.query_text)}"'
    elif session.query_mode == "composed":
        q_label = "Refining composed query"
    elif session.query_mode == "image":
        q_label = "Refining image query"
    else:
        q_label = "Refining results"
    round_str = f"Round {session.round_num}" if session.round_num > 0 else "Initial"
    return (
        '<div class="cs-icon-strip">'
        f'<span class="cs-summary-line" style="margin-right:4px;">{q_label}</span>'
        f'<span class="cs-summary-muted" style="margin-left:0;margin-right:8px;">{round_str}</span>'
        f'<span class="cs-icon-slot" title="Relevant">{up_svg}<span>{pos_cnt}</span></span>'
        f'<span class="cs-icon-slot" title="Not Relevant">{dn_svg}<span>{neg_cnt}</span></span>'
        "</div>"
    )


def _grid_and_icon_style_html(
    session: SearchSession,
    refine_mode: bool = False,
    help_open: bool = False,
) -> str:
    """Emit zero-reload CSS rules for rated outlines, active icons, search lock, and drawer scroll lock."""
    rules: list[str] = []

    if refine_mode:
        rules.append(
            ".cs-search-stage { opacity: 0.52 !important; transition: opacity 0.18s ease !important; }"
        )
    if help_open:
        rules.append(
            "html, body { overflow: hidden !important; }"
        )

    def _tile_outline_rule(gallery_cls: str, idx: int, color: str) -> str:
        return (
            f".{gallery_cls} .grid-container > :nth-child({idx}),"
            f".{gallery_cls} .grid-container > :nth-child({idx}) .thumbnail-item {{"
            f"border: 3px solid {color} !important;"
            f"outline: 2px solid {color} !important;"
            f"outline-offset: -2px !important;"
            "border-radius: 10px !important; }"
        )

    for idx, res in enumerate(session.main_results, 1):
        lbl = session.judgments.get(res.image_id)
        if lbl == "relevant":
            rules.append(_tile_outline_rule("cs-main-gallery", idx, "#16a34a"))
        elif lbl == "non_relevant":
            rules.append(_tile_outline_rule("cs-main-gallery", idx, "#dc2626"))

    for idx, res in enumerate(session.explore_results, 1):
        lbl = session.judgments.get(res.image_id)
        if lbl == "relevant":
            rules.append(_tile_outline_rule("cs-explore-gallery", idx, "#16a34a"))
        elif lbl == "non_relevant":
            rules.append(_tile_outline_rule("cs-explore-gallery", idx, "#dc2626"))

    img_id = session.selected_image_id
    if img_id:
        j = session.judgments.get(img_id)
        if j == "relevant":
            rules.append(
                "#cs-btn-up { background: rgba(22, 163, 74, 0.14) !important;"
                "border-color: #16a34a !important; }"
                "#cs-btn-up img { filter: none !important; opacity: 1 !important; }"
            )
        elif j == "non_relevant":
            rules.append(
                "#cs-btn-down { background: rgba(220, 38, 38, 0.14) !important;"
                "border-color: #dc2626 !important; }"
                "#cs-btn-down img { filter: none !important; opacity: 1 !important; }"
            )
        if session.is_bookmarked(img_id):
            rules.append(
                "#cs-btn-save { background: rgba(217, 119, 6, 0.16) !important;"
                "border-color: #d97706 !important; }"
                "#cs-btn-save img { filter: none !important; opacity: 1 !important; }"
            )

    if not rules:
        return ""
    return f"<style>{''.join(rules)}</style>"


def _selected_metadata_html(session: SearchSession, gallery: GalleryIndex) -> str:
    img_id = session.selected_image_id
    if not img_id or not gallery.has_image(img_id):
        return ""

    j = session.judgments.get(img_id)
    if j == "relevant":
        judge_text = "Relevant"
    elif j == "non_relevant":
        judge_text = "Not Relevant"
    else:
        judge_text = "Not rated"

    saved_text = "Saved" if session.is_bookmarked(img_id) else "Not saved"

    source_txt = "Saved Collection"
    sim_txt = "N/A"
    for rank, r in enumerate(session.main_results, 1):
        if r.image_id == img_id:
            source_txt = f"Result #{rank}"
            sim_txt = f"{r.score:.3f}"
            break
    else:
        for rank, r in enumerate(session.explore_results, 1):
            if r.image_id == img_id:
                source_txt = f"Suggestion #{rank}"
                sim_txt = f"{r.score:.3f}"
                break

    return f"""
    <div class="cs-meta-clean">
      <div class="cs-meta-header">
        <span class="cs-meta-title">Image {html.escape(img_id)}</span>
      </div>
      <div class="cs-meta-grid">
        <div><span class="cs-meta-label">Similarity to your search:</span><span class="cs-meta-value">{html.escape(sim_txt)}</span></div>
        <div><span class="cs-meta-label">Position:</span><span class="cs-meta-value">{html.escape(source_txt)}</span></div>
        <div><span class="cs-meta-label">Rating:</span><span class="cs-meta-value">{html.escape(judge_text)}</span></div>
        <div><span class="cs-meta-label">Collection:</span><span class="cs-meta-value">{html.escape(saved_text)}</span></div>
      </div>
    </div>
    """


def _compact_query_summary_html(
    mode: str,
    ref_image: str | None,
    ref_id: str | None,
    lam: float,
) -> str:
    thumb_html = ""
    if ref_image and Path(ref_image).is_file():
        try:
            with Image.open(ref_image) as im:
                im_rgb = im.convert("RGB")
                im_rgb.thumbnail((64, 64))
                import io

                buf = io.BytesIO()
                im_rgb.save(buf, format="JPEG", quality=80)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                thumb_html = f'<img class="cs-compact-thumb" src="data:image/jpeg;base64,{b64}" alt="" />'
        except Exception:
            thumb_html = ""

    ref_desc = f"Gallery image {html.escape(ref_id)}" if ref_id else "Uploaded reference image"
    if mode == MODE_COMPOSED:
        detail = f"{ref_desc} · Balance {lam:.2f} (0 = Image, 1 = Text)"
    else:
        detail = f"Searching by {ref_desc.lower()}"
    return f'<div class="cs-compact-summary">{thumb_html}<span>{detail}</span></div>'


def _ref_status_html(ref_id: str | None, has_image: bool, mode: str = MODE_IMAGE) -> str:
    if ref_id:
        if mode == MODE_COMPOSED:
            return f'<div class="cs-upload-note">Using gallery image <b>{html.escape(ref_id)}</b> as reference</div>'
        return (
            f'<div class="cs-upload-note">Using gallery image <b>{html.escape(ref_id)}</b> as reference'
            f'<br>(switch to Image + Text to add text guidance)</div>'
        )
    if has_image:
        return '<div class="cs-upload-note">Reference image ready</div>'
    return '<div class="cs-upload-note">Upload a photo or select "Use as Reference" on any result</div>'


def _saved_header_html(session: SearchSession) -> str:
    if not session.bookmarks:
        return '<div class="cs-empty">No saved images yet. Click Save on any search result to build your collection.</div>'
    return f'<div class="cs-summary-line">Saved Collection <span class="cs-summary-muted">{len(session.bookmarks)} image(s) · preserved across searches and resets</span></div>'


def _broader_sub_html(session: SearchSession) -> str:
    shown = len(session.explore_results)
    rem = session.explore_remaining_count
    pool_start = RETRIEVAL_CONFIG.explore_pool_start + 1
    pool_end = RETRIEVAL_CONFIG.explore_pool_end
    more_txt = f"{rem} more available to browse" if rem > 0 else "all candidates shown"
    return (
        f'<div class="cs-side-sub">Showing <b>{shown}</b> diverse picks from ranks {pool_start}–{pool_end} '
        f"({more_txt}). Click any photo you find relevant, click again to unselect, then save feedback.</div>"
    )


def _load_more_btn_update(session: SearchSession):
    rem = session.explore_remaining_count
    if rem > 0:
        n = min(RETRIEVAL_CONFIG.explore_k, rem)
        return gr.update(value=f"Load {n} More ({rem} left)", visible=True, interactive=True)
    return gr.update(value="All candidates shown", visible=False, interactive=False)


def _help_drawer_status_html(session: SearchSession) -> str:
    pos_cnt, neg_cnt = session.judgment_counts()
    up_svg = SVG_THUMBS_UP_ON if pos_cnt > 0 else SVG_THUMBS_UP_OFF
    extra = f" · {neg_cnt} Not Relevant" if neg_cnt > 0 else ""
    return (
        '<div class="cs-icon-strip">'
        f'<span class="cs-icon-slot">{up_svg}<span>{pos_cnt} Relevant{extra}</span></span>'
        "</div>"
    )


def _apply_btn_update(session: SearchSession):
    if session.has_pending_judgments():
        return gr.update(value="Apply Refinement", variant="primary")
    return gr.update(value="Apply Refinement", variant="secondary")


def _refine_toggle_update(session: SearchSession):
    pos_cnt, neg_cnt = session.judgment_counts()
    if pos_cnt > 0 or neg_cnt > 0:
        return gr.update(value=f"Refine Results (+{pos_cnt} / -{neg_cnt})", variant="secondary")
    return gr.update(value="Refine Results", variant="secondary")


def _help_toggle_update(help_open: bool):
    if help_open:
        return gr.update(value="Hide Broader Matches", variant="primary")
    return gr.update(value="View Broader Matches", variant="secondary")


def _help_save_btn_update(session: SearchSession):
    if session.has_pending_judgments():
        return gr.update(value="Save Feedback", variant="primary")
    return gr.update(value="Save Feedback", variant="secondary")


def build_demo(service: SearchEngineService) -> gr.Blocks:
    gallery = service.gallery

    def _mode_ui_updates(mode: str):
        is_text = mode == MODE_TEXT
        is_img = mode == MODE_IMAGE
        is_comp = mode == MODE_COMPOSED
        return (
            mode,
            gr.update(variant="primary" if is_text else "secondary"),
            gr.update(variant="primary" if is_img else "secondary"),
            gr.update(variant="primary" if is_comp else "secondary"),
            gr.update(visible=is_text or is_comp),    # query_row
            gr.update(visible=is_img or is_comp),     # upload_stage (expanded on mode switch)
            gr.update(visible=is_img),                # image_search_btn_wrap
            gr.update(visible=is_comp),               # lambda_slider
            gr.update(visible=False),                 # compact_query_bar
        )

    def on_start_loading():
        """Immediately blank previous results, hide stale inspector, and show shimmer skeleton."""
        return (
            gr.update(visible=False),              # inspector_group
            None,                                  # selected_preview
            "",                                    # selected_info_html
            "",                                    # grid_rating_style_html
            gr.update(visible=False),              # initial_empty_html
            gr.update(value=[], visible=False),    # main_gallery (blanked immediately)
            gr.update(visible=True),               # loading_skeleton_html
        )

    def _search_lock_updates(locked: bool):
        unlocked = not locked
        return (
            gr.update(interactive=unlocked),  # mode_text_btn
            gr.update(interactive=unlocked),  # mode_image_btn
            gr.update(interactive=unlocked),  # mode_comp_btn
            gr.update(interactive=unlocked),  # text_input
            gr.update(interactive=unlocked),  # search_btn
            gr.update(interactive=unlocked),  # ref_image_input
            gr.update(interactive=unlocked),  # paste_btn
            gr.update(interactive=unlocked),  # clear_ref_btn
            gr.update(interactive=unlocked),  # image_search_btn
            gr.update(interactive=unlocked),  # lambda_slider
            gr.update(interactive=unlocked),  # expand_query_btn
        )

    def _render_search_results(
        session: SearchSession,
        ref_id: str | None,
        refine_mode: bool,
        help_open: bool,
        *,
        collapse_upload: bool = False,
        mode: str = MODE_TEXT,
        ref_image: str | None = None,
        lam: float = RETRIEVAL_CONFIG.default_lambda,
    ):
        has_results = session.q0 is not None
        should_collapse = collapse_upload and has_results and mode in (MODE_IMAGE, MODE_COMPOSED)
        if should_collapse:
            upload_upd = gr.update(visible=False)
            compact_bar_upd = gr.update(visible=True)
            compact_html = _compact_query_summary_html(mode, ref_image, ref_id, lam)
            expand_label = "Edit Image & Balance" if mode == MODE_COMPOSED else "Change Image"
            expand_btn_upd = gr.update(value=expand_label)
        else:
            upload_upd = gr.update()
            compact_bar_upd = gr.update()
            compact_html = gr.update()
            expand_btn_upd = gr.update()

        return (
            session,
            ref_id,
            refine_mode,
            help_open,
            _grid_and_icon_style_html(session, refine_mode=refine_mode, help_open=has_results and help_open),
            upload_upd,
            compact_bar_upd,
            compact_html,
            expand_btn_upd,
            gr.update(visible=has_results and not refine_mode),
            _toolbar_summary_html(session),
            gr.update(visible=has_results and refine_mode),
            _refine_status_html(session),
            _apply_btn_update(session),
            gr.update(visible=False),
            None,
            "",
            gr.update(visible=refine_mode),
            gr.update(visible=refine_mode),
            gr.update(visible=not has_results),
            gr.update(visible=False),
            gr.update(value=_gallery_items(session.main_results, gallery, "#"), visible=has_results),
            gr.update(visible=has_results and help_open),
            _broader_sub_html(session),
            _gallery_items(session.explore_results, gallery, "S"),
            _load_more_btn_update(session),
            _help_drawer_status_html(session),
            _help_save_btn_update(session),
            _bookmark_gallery_update(gallery, session),
            _saved_header_html(session),
            _help_toggle_update(help_open),
            _help_toggle_update(help_open),
            _refine_toggle_update(session),
            *_search_lock_updates(has_results and refine_mode),
        )

    def on_expand_query(mode: str):
        """Re-expand the full Image / Image + Text search area when user wants to search again."""
        is_img = mode == MODE_IMAGE
        is_comp = mode == MODE_COMPOSED
        return (
            gr.update(visible=is_img or is_comp),
            gr.update(visible=is_img),
            gr.update(visible=is_comp),
            gr.update(visible=False),
        )

    def on_search(
        mode: str,
        text_query: str,
        ref_image: str | None,
        lam: float,
        session: SearchSession | None,
        ref_id: str | None,
        refine_mode: bool,
        help_open: bool,
    ):
        session = _ensure_session(session)
        text_clean = (text_query or "").strip()

        use_text = mode in (MODE_TEXT, MODE_COMPOSED)
        use_img = mode in (MODE_IMAGE, MODE_COMPOSED)

        if use_text and not use_img and not text_clean:
            gr.Warning("Enter a text query to search.")
            return _render_search_results(session, ref_id, refine_mode, help_open)
        if use_img and not use_text and not ref_image:
            gr.Warning("Upload or select a reference image to search.")
            return _render_search_results(session, ref_id, refine_mode, help_open)
        if use_text and use_img and not text_clean and not ref_image:
            gr.Warning("Provide a text query, a reference image, or both.")
            return _render_search_results(session, ref_id, refine_mode, help_open)

        try:
            is_composed = bool(use_text and text_clean and use_img and ref_image)
            text_vec = None
            image_vec = None
            active_ref_id = None
            if is_composed:
                # Preserve MMRet-large's learned raw feature norms so lam=0.50
                # matches MMRet's native encode_multimodal(image, text) exactly.
                text_vec = service.encode_text(text_clean, normalize=False)
                if ref_id and gallery.has_image(ref_id):
                    active_ref_id = ref_id
                    image_vec = service.encode_image(
                        gallery.get_image_path(ref_id), normalize=False
                    )
                else:
                    image_vec = service.encode_image(ref_image, normalize=False)
            else:
                text_vec = (
                    service.encode_text(text_clean, normalize=True)
                    if (use_text and text_clean)
                    else None
                )
                if use_img and ref_image:
                    if ref_id and gallery.has_image(ref_id):
                        image_vec = gallery.get_vector(ref_id)
                        active_ref_id = ref_id
                    else:
                        image_vec = service.encode_image(ref_image, normalize=True)

            session.start_query(
                gallery=gallery,
                text_vec=text_vec,
                image_vec=image_vec,
                lam=float(lam),
                query_text=text_clean if use_text else "",
                query_image_id=active_ref_id,
            )
            refine_mode = False
            return _render_search_results(
                session,
                ref_id,
                refine_mode,
                help_open,
                collapse_upload=True,
                mode=mode,
                ref_image=ref_image,
                lam=float(lam),
            )
        except Exception as exc:
            gr.Warning(f"Search error: {exc}")

        return _render_search_results(session, ref_id, refine_mode, help_open)

    def _refine_mode_transition(session: SearchSession, new_mode: bool, help_open: bool = False):
        has_results = session.q0 is not None
        active = has_results and new_mode
        return (
            active,
            _grid_and_icon_style_html(session, refine_mode=active, help_open=has_results and help_open),
            gr.update(visible=has_results and not active),  # results_toolbar
            gr.update(visible=active),                      # refine_bar
            _refine_status_html(session),
            _apply_btn_update(session),
            gr.update(visible=active),                      # rel_btn
            gr.update(visible=active),                      # nonrel_btn
            _refine_toggle_update(session),
            *_search_lock_updates(active),
        )

    def on_enter_refine_mode(session: SearchSession | None, help_open: bool):
        session = _ensure_session(session)
        if session.q0 is None:
            gr.Warning("Run a search first.")
            return _refine_mode_transition(session, False, help_open=False)
        return _refine_mode_transition(session, True, help_open=help_open)

    def on_exit_refine_mode(session: SearchSession | None, help_open: bool):
        session = _ensure_session(session)
        return _refine_mode_transition(session, False, help_open=help_open)

    def on_toggle_help_panel(session: SearchSession | None, refine_mode: bool, help_open: bool):
        session = _ensure_session(session)
        if session.q0 is None:
            gr.Warning("Run a search first.")
            upd = _help_toggle_update(False)
            return False, _grid_and_icon_style_html(session, refine_mode=refine_mode, help_open=False), gr.update(visible=False), upd, upd
        new_open = not help_open
        upd = _help_toggle_update(new_open)
        return new_open, _grid_and_icon_style_html(session, refine_mode=refine_mode, help_open=new_open), gr.update(visible=new_open), upd, upd

    def on_close_help_panel(session: SearchSession | None, refine_mode: bool):
        session = _ensure_session(session)
        upd = _help_toggle_update(False)
        return False, _grid_and_icon_style_html(session, refine_mode=refine_mode, help_open=False), gr.update(visible=False), upd, upd

    def _select_photo(session: SearchSession, refine_mode: bool):
        img_id = session.selected_image_id
        if not img_id or not gallery.has_image(img_id):
            return (
                session,
                _grid_and_icon_style_html(session, refine_mode=refine_mode),
                gr.update(visible=False),
                None,
                "",
                gr.update(visible=refine_mode),
                gr.update(visible=refine_mode),
            )
        img_path = str(gallery.get_image_path(img_id))
        return (
            session,
            _grid_and_icon_style_html(session, refine_mode=refine_mode),
            gr.update(visible=True),
            img_path,
            _selected_metadata_html(session, gallery),
            gr.update(visible=refine_mode),
            gr.update(visible=refine_mode),
        )

    def on_select_main(evt: gr.SelectData, session: SearchSession | None, refine_mode: bool):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.main_results):
            session.selected_image_id = session.main_results[idx].image_id
        return _select_photo(session, refine_mode)

    def on_select_explore_quick_vote(
        evt: gr.SelectData,
        session: SearchSession | None,
        refine_mode: bool,
    ):
        """One-click toggle Relevant directly inside the Broader Matches overlay."""
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.explore_results):
            img_id = session.explore_results[idx].image_id
            if session.judgments.get(img_id) == "relevant":
                session.undo_judgment(img_id)
            else:
                session.set_judgment(img_id, "relevant")
        return (
            session,
            _grid_and_icon_style_html(session, refine_mode=refine_mode, help_open=True),
            _refine_status_html(session),
            _apply_btn_update(session),
            _help_drawer_status_html(session),
            _help_save_btn_update(session),
        )

    def on_load_more_explore(session: SearchSession | None, refine_mode: bool):
        """Append the next batch of diverse MMR candidates from ranks 41-120."""
        session = _ensure_session(session)
        session.load_more_explore(gallery, batch_size=RETRIEVAL_CONFIG.explore_k)
        return (
            session,
            _grid_and_icon_style_html(session, refine_mode=refine_mode, help_open=True),
            _broader_sub_html(session),
            _gallery_items(session.explore_results, gallery, "S"),
            _load_more_btn_update(session),
        )

    def on_save_help_feedback(session: SearchSession | None, refine_mode: bool):
        """Close the Broader Matches drawer while keeping all selected feedback saved."""
        session = _ensure_session(session)
        next_refine = True if session.has_pending_judgments() else refine_mode
        upd = _help_toggle_update(False)
        return (
            False,
            gr.update(visible=False),
            upd,
            upd,
            *_refine_mode_transition(session, next_refine, help_open=False),
        )

    def on_open_zoom(session: SearchSession | None):
        session = _ensure_session(session)
        img_id = session.selected_image_id
        if not img_id or not gallery.has_image(img_id):
            return gr.update(visible=False), None, ""
        img_path = str(gallery.get_image_path(img_id))
        sim_part = ""
        for rank, r in enumerate(session.main_results, 1):
            if r.image_id == img_id:
                sim_part = f" · Result #{rank} · Similarity to your search: {r.score:.3f}"
                break
        caption = f'<div class="cs-lightbox-caption">Image {html.escape(img_id)}{html.escape(sim_part)}</div>'
        return gr.update(visible=True), img_path, caption

    def on_close_zoom():
        return gr.update(visible=False), None, ""

    def on_close_inspector(session: SearchSession | None, refine_mode: bool):
        session = _ensure_session(session)
        session.selected_image_id = None
        return (
            session,
            _grid_and_icon_style_html(session, refine_mode=refine_mode),
            gr.update(visible=False),
            None,
            "",
        )

    def on_judge_toggle(label: str, session: SearchSession | None, refine_mode: bool):
        """Toggle a relevance rating on/off (clicking active thumb removes judgment)."""
        session = _ensure_session(session)
        img_id = session.selected_image_id
        if not img_id:
            gr.Warning("Select an image first.")
        elif session.q0 is None:
            gr.Warning("Run a search first.")
        elif session.judgments.get(img_id) == label:
            session.undo_judgment(img_id)
        else:
            session.set_judgment(img_id, label)  # type: ignore[arg-type]

        return (
            session,
            _grid_and_icon_style_html(session, refine_mode=refine_mode),
            _selected_metadata_html(session, gallery),
            _refine_status_html(session),
            _apply_btn_update(session),
            _help_drawer_status_html(session),
            _help_save_btn_update(session),
        )

    def on_toggle_bookmark(session: SearchSession | None, refine_mode: bool):
        session = _ensure_session(session)
        if not session.selected_image_id:
            gr.Warning("Select an image first.")
        else:
            session.toggle_bookmark(session.selected_image_id)
        return (
            session,
            _grid_and_icon_style_html(session, refine_mode=refine_mode),
            _selected_metadata_html(session, gallery),
            _bookmark_gallery_update(gallery, session),
            _saved_header_html(session),
        )

    def on_apply_refinement(
        session: SearchSession | None,
        ref_id: str | None,
        refine_mode: bool,
        help_open: bool,
    ):
        session = _ensure_session(session)
        if not session.has_pending_judgments():
            gr.Warning("Mark at least one image Relevant or Not Relevant before applying.")
        else:
            session.refine(gallery)
        return _render_search_results(session, ref_id, refine_mode, help_open)

    def on_reset_feedback(
        session: SearchSession | None,
        ref_id: str | None,
        refine_mode: bool,
        help_open: bool,
    ):
        session = _ensure_session(session)
        session.reset_feedback(gallery)
        return _render_search_results(session, ref_id, refine_mode, help_open)

    def on_ref_upload(ref_image: str | None):
        has_img = bool(ref_image)
        return None, _ref_status_html(None, has_img), gr.update(visible=has_img)

    def on_paste_b64(data_url: str | None):
        """Receive client-compressed JPEG data URL from Paste from Clipboard button."""
        if not data_url:
            return gr.update(), gr.update(), gr.update(), gr.update()
        if data_url.startswith("ERR:"):
            gr.Warning(data_url[4:])
            return gr.update(), gr.update(), gr.update(), gr.update()
        try:
            header, b64 = data_url.split(",", 1)
            raw = base64.b64decode(b64)
            PASTE_DIR.mkdir(parents=True, exist_ok=True)
            out_path = PASTE_DIR / f"paste_{uuid.uuid4().hex[:10]}.jpg"
            out_path.write_bytes(raw)
            return str(out_path), None, _ref_status_html(None, True), gr.update(visible=True)
        except Exception as exc:
            gr.Warning(f"Could not read pasted image: {exc}")
            return gr.update(), gr.update(), gr.update(), gr.update()

    def on_clear_ref():
        return None, None, _ref_status_html(None, False), gr.update(visible=False)

    def on_use_as_reference(session: SearchSession | None, ref_id: str | None):
        session = _ensure_session(session)
        img_id = session.selected_image_id
        if not img_id or not gallery.has_image(img_id):
            gr.Warning("Select an image first.")
            return (
                session,
                ref_id,
                *[gr.update() for _ in range(31)],
            )

        img_path = str(gallery.get_image_path(img_id))
        mode_vals = _mode_ui_updates(MODE_IMAGE)
        # Always exit refine mode & unlock search stage so user can run their new reference query
        return (
            session,
            img_id,
            *mode_vals,
            img_path,
            _ref_status_html(img_id, True),
            gr.update(visible=True),
            gr.update(selected="tab_search"),
            False,
            _grid_and_icon_style_html(session, refine_mode=False),
            gr.update(visible=session.q0 is not None),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            _refine_toggle_update(session),
            *_search_lock_updates(False),
        )

    def on_select_saved(evt: gr.SelectData, session: SearchSession | None):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.bookmarks):
            img_id = session.bookmarks[idx]
            session.selected_image_id = img_id
            img_path = str(gallery.get_image_path(img_id)) if gallery.has_image(img_id) else None
            meta = (
                '<div class="cs-meta-clean">'
                f'<div class="cs-meta-header"><span class="cs-meta-title">Image {html.escape(img_id)}</span>'
                f'<span class="cs-icon-slot">{SVG_BOOKMARK_ON}<span>Saved</span></span></div>'
                '<div class="cs-meta-grid"><div><span class="cs-meta-label">Collection:</span>'
                '<span class="cs-meta-value">Saved Collection</span></div></div>'
                "</div>"
            )
            return session, gr.update(visible=True), img_path, meta
        return session, gr.update(visible=False), None, ""

    def on_remove_saved(session: SearchSession | None):
        session = _ensure_session(session)
        img_id = session.selected_image_id
        if img_id and session.is_bookmarked(img_id):
            session.toggle_bookmark(img_id)
        else:
            gr.Warning("Select a saved image first.")
        return (
            session,
            _bookmark_gallery_update(gallery, session),
            _saved_header_html(session),
            gr.update(visible=False),
            None,
            "",
        )

    initial_session = SearchSession()

    with gr.Blocks(title="Visual Search - 24125060") as demo:
        session_state = gr.State(value=None)
        ref_id_state = gr.State(value=None)
        mode_state = gr.State(value=MODE_TEXT)
        refine_mode_state = gr.State(value=False)
        help_open_state = gr.State(value=False)

        grid_rating_style_html = gr.HTML("", elem_classes=["cs-hidden-style"])

        gr.HTML(
            f'<div class="cs-brand">'
            f'<div class="cs-brand-title">APCSearch Extended</div>'
            f'<div class="cs-brand-sub">{len(gallery):,} NLVR2 photographs · MMRet-large</div>'
            f"</div>"
        )

        with gr.Tabs(selected="tab_search") as top_tabs:
            # ── TAB 1: SEARCH ────────────────────────────────────────────────
            with gr.Tab("Search", id="tab_search"):
                with gr.Column(elem_classes=["cs-search-stage"]):
                    # Single-row segmented mode switcher
                    with gr.Row(elem_classes=["cs-mode-bar"], equal_height=False):
                        mode_text_btn = gr.Button(MODE_TEXT, variant="primary", size="sm")
                        mode_image_btn = gr.Button(MODE_IMAGE, variant="secondary", size="sm")
                        mode_comp_btn = gr.Button(MODE_COMPOSED, variant="secondary", size="sm")

                    # Same-row query box + Search button
                    with gr.Row(elem_classes=["cs-query-row"], equal_height=False) as query_row:
                        text_input = gr.Textbox(
                            label="Search",
                            show_label=False,
                            placeholder="Search photos (e.g., a dog playing on the beach)",
                            lines=1,
                            max_lines=1,
                            container=False,
                        )
                        search_btn = gr.Button(
                            "Search",
                            variant="primary",
                            icon=_icon("search"),
                            elem_classes=["cs-search-btn"],
                        )

                    # Centered, clean Reference Image upload box
                    with gr.Column(visible=False, elem_classes=["cs-upload-stage"]) as upload_stage:
                        paste_payload = gr.Textbox(visible=False)
                        ref_image_input = gr.Image(
                            label="Reference Image",
                            type="filepath",
                            format="jpeg",
                            height=220,
                            sources=["upload"],
                        )
                        with gr.Column(elem_classes=["cs-upload-footer"]):
                            ref_status_html = gr.HTML(_ref_status_html(None, False), container=False)
                            with gr.Row(elem_classes=["cs-upload-actions"], equal_height=False):
                                paste_btn = gr.Button(
                                    "Paste from clipboard",
                                    variant="secondary",
                                    icon=_icon("clipboard"),
                                    size="sm",
                                    elem_classes=["cs-compact-btn"],
                                )
                                clear_ref_btn = gr.Button(
                                    "Clear",
                                    variant="secondary",
                                    size="sm",
                                    visible=False,
                                    elem_classes=["cs-compact-btn"],
                                )

                        with gr.Row(visible=False, elem_classes=["cs-img-search-wrap"]) as image_search_btn_wrap:
                            image_search_btn = gr.Button(
                                "Search by Image",
                                variant="primary",
                                icon=_icon("search"),
                                size="sm",
                            )

                        lambda_slider = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=RETRIEVAL_CONFIG.default_lambda,
                            step=0.05,
                            label="Modality Balance (0 = Image, 1 = Text only)",
                            info="Controls how strongly the text modifies the reference image. 0.5 is the default balance.",
                            visible=False,
                        )

                    # Compact 1-line summary bar shown after searching in Image / Image + Text mode
                    with gr.Row(visible=False, elem_classes=["cs-compact-query-bar"], equal_height=False) as compact_query_bar:
                        compact_query_html = gr.HTML("", container=False)
                        expand_query_btn = gr.Button(
                            "Change Image",
                            variant="secondary",
                            size="sm",
                            elem_classes=["cs-compact-btn"],
                        )

                # Single-row results toolbar
                with gr.Row(visible=False, elem_classes=["cs-toolbar"], equal_height=False) as results_toolbar:
                    toolbar_summary_html = gr.HTML("")
                    with gr.Row(elem_classes=["cs-btn-row"], equal_height=False):
                        refine_toggle_btn = gr.Button(
                            "Refine Results",
                            variant="secondary",
                            icon=_icon("sliders"),
                            size="sm",
                            elem_classes=["cs-compact-btn"],
                        )
                        help_toggle_btn = gr.Button(
                            "View Broader Matches",
                            variant="secondary",
                            icon=_icon("compass"),
                            size="sm",
                            elem_classes=["cs-compact-btn"],
                        )

                # Unified Refine bar (replaces normal toolbar when in Refine mode — single bar!)
                with gr.Row(visible=False, elem_classes=["cs-refine-bar"], equal_height=False) as refine_bar:
                    refine_status_html = gr.HTML(_refine_status_html(initial_session))
                    with gr.Row(elem_classes=["cs-btn-row"], equal_height=False):
                        refine_help_toggle_btn = gr.Button(
                            "View Broader Matches",
                            variant="secondary",
                            icon=_icon("compass"),
                            size="sm",
                            elem_classes=["cs-compact-btn"],
                        )
                        apply_refine_btn = gr.Button(
                            "Apply Refinement",
                            variant="secondary",
                            size="sm",
                            elem_classes=["cs-compact-btn"],
                        )
                        reset_btn = gr.Button(
                            "Reset",
                            variant="secondary",
                            icon=_icon("reset"),
                            size="sm",
                            elem_classes=["cs-compact-btn"],
                        )
                        done_refine_btn = gr.Button(
                            "Exit Refine",
                            variant="secondary",
                            size="sm",
                            elem_classes=["cs-compact-btn"],
                        )

                # Selected Image Inspector (frozen floating bottom dock; cleared on reload)
                with gr.Column(visible=False, elem_classes=["cs-inspector"]) as inspector_group:
                    with gr.Row(equal_height=False, elem_classes=["cs-inspector-row"]):
                        with gr.Column(elem_classes=["cs-inspector-thumb-col"]):
                            selected_preview = gr.Image(
                                label="Selected Image",
                                show_label=False,
                                interactive=False,
                                height=104,
                                elem_classes=["cs-preview-img"],
                            )
                        with gr.Column(scale=4):
                            selected_info_html = gr.HTML("", container=False)
                            with gr.Row(elem_classes=["cs-btn-row"], equal_height=False):
                                rel_btn = gr.Button(
                                    "",
                                    variant="secondary",
                                    icon=_icon("thumbs-up"),
                                    size="sm",
                                    visible=False,
                                    elem_id="cs-btn-up",
                                    elem_classes=["cs-icon-btn"],
                                )
                                nonrel_btn = gr.Button(
                                    "",
                                    variant="secondary",
                                    icon=_icon("thumbs-down"),
                                    size="sm",
                                    visible=False,
                                    elem_id="cs-btn-down",
                                    elem_classes=["cs-icon-btn"],
                                )
                                bookmark_btn = gr.Button(
                                    "",
                                    variant="secondary",
                                    icon=_icon("bookmark"),
                                    size="sm",
                                    elem_id="cs-btn-save",
                                    elem_classes=["cs-icon-btn"],
                                )
                                zoom_btn = gr.Button(
                                    "Zoom",
                                    variant="secondary",
                                    icon=_icon("maximize"),
                                    size="sm",
                                    elem_classes=["cs-compact-btn"],
                                )
                                use_ref_btn = gr.Button(
                                    "Use as Reference",
                                    variant="secondary",
                                    icon=_icon("reference"),
                                    size="sm",
                                    elem_classes=["cs-compact-btn"],
                                )
                                close_inspector_btn = gr.Button(
                                    "Close",
                                    variant="secondary",
                                    size="sm",
                                    elem_classes=["cs-compact-btn"],
                                )

                # Full-width main results grid (never squished by the Help overlay)
                initial_empty_html = gr.HTML(
                    f'<div class="cs-empty">Search {len(gallery):,} NLVR2 photographs by text, reference image, or both.</div>'
                )
                loading_skeleton_html = gr.HTML(
                    '<div class="cs-skeleton-grid">'
                    + "".join('<div class="cs-skeleton-tile"></div>' for _ in range(10))
                    + "</div>",
                    visible=False,
                    container=False,
                    elem_classes=["cs-skeleton-wrap"],
                )
                main_gallery = gr.Gallery(
                    label="Results",
                    show_label=False,
                    columns=5,
                    rows=7,
                    height="auto",
                    object_fit="cover",
                    allow_preview=False,
                    visible=False,
                    elem_classes=["cs-gallery", "cs-main-gallery"],
                )

                # Fixed right slide-in overlay drawer ("Broader Matches")
                with gr.Column(visible=False, elem_classes=["cs-side-panel"]) as side_panel:
                    with gr.Column(elem_classes=["cs-side-sticky-head"]):
                        with gr.Row(elem_classes=["cs-side-header"], equal_height=False):
                            gr.HTML('<div class="cs-side-title">Broader Matches</div>', container=False)
                            close_help_btn = gr.Button(
                                "Close",
                                variant="secondary",
                                size="sm",
                                elem_classes=["cs-compact-btn"],
                            )
                        broader_header_html = gr.HTML(_broader_sub_html(initial_session), container=False)
                    with gr.Column(elem_classes=["cs-side-scroll"]):
                        explore_gallery = gr.Gallery(
                            label="Broader Matches",
                            show_label=False,
                            columns=2,
                            rows=3,
                            height="auto",
                            object_fit="cover",
                            allow_preview=False,
                            elem_classes=["cs-gallery", "cs-explore-gallery"],
                        )
                        with gr.Row(elem_classes=["cs-load-more-wrap"]):
                            load_more_explore_btn = gr.Button(
                                "Load 6 More",
                                variant="secondary",
                                size="sm",
                                visible=False,
                                elem_classes=["cs-compact-btn"],
                            )
                    with gr.Row(elem_classes=["cs-side-footer"], equal_height=False):
                        help_status_html = gr.HTML(_help_drawer_status_html(initial_session))
                        help_save_btn = gr.Button(
                            "Save Feedback",
                            variant="secondary",
                            size="sm",
                            elem_classes=["cs-compact-btn"],
                        )

            # ── TAB 2: SAVED COLLECTION ──────────────────────────────────────
            with gr.Tab("Saved Collection", id="tab_saved"):
                saved_header_html = gr.HTML(_saved_header_html(initial_session))
                with gr.Column(visible=False, elem_classes=["cs-inspector"]) as saved_inspector:
                    with gr.Row(equal_height=False, elem_classes=["cs-inspector-row"]):
                        with gr.Column(elem_classes=["cs-inspector-thumb-col"]):
                            saved_preview = gr.Image(
                                label="Saved Image",
                                show_label=False,
                                interactive=False,
                                height=104,
                                elem_classes=["cs-preview-img"],
                            )
                        with gr.Column(scale=4):
                            saved_info_html = gr.HTML("", container=False)
                            with gr.Row(elem_classes=["cs-btn-row"], equal_height=False):
                                saved_zoom_btn = gr.Button(
                                    "Zoom",
                                    variant="secondary",
                                    icon=_icon("maximize"),
                                    size="sm",
                                    elem_classes=["cs-compact-btn"],
                                )
                                saved_use_ref_btn = gr.Button(
                                    "Use as Reference",
                                    variant="secondary",
                                    icon=_icon("reference"),
                                    size="sm",
                                    elem_classes=["cs-compact-btn"],
                                )
                                saved_remove_btn = gr.Button(
                                    "Remove from Saved",
                                    variant="secondary",
                                    icon=_icon("remove"),
                                    size="sm",
                                    elem_classes=["cs-compact-btn"],
                                )
                bookmarks_gallery = gr.Gallery(
                    label="Saved Collection",
                    show_label=False,
                    columns=5,
                    rows=2,
                    height="auto",
                    object_fit="cover",
                    allow_preview=False,
                    visible=False,
                    elem_classes=["cs-gallery", "cs-saved-gallery"],
                )

        # Fullscreen Zoom Lightbox Modal (shared across Search & Saved Collection)
        with gr.Column(visible=False, elem_classes=["cs-lightbox"]) as zoom_modal:
            with gr.Column(elem_classes=["cs-lightbox-inner"]):
                with gr.Row(elem_classes=["cs-lightbox-bar"], equal_height=False):
                    zoom_caption_html = gr.HTML("", container=False)
                    close_zoom_btn = gr.Button(
                        "Close",
                        variant="secondary",
                        size="sm",
                        elem_classes=["cs-compact-btn"],
                    )
                zoom_image = gr.Image(
                    label="Zoomed Image",
                    show_label=False,
                    interactive=False,
                    elem_classes=["cs-lightbox-img"],
                )

        # ── EVENT WIRING ─────────────────────────────────────────────────────
        mode_outputs = [
            mode_state,
            mode_text_btn,
            mode_image_btn,
            mode_comp_btn,
            query_row,
            upload_stage,
            image_search_btn_wrap,
            lambda_slider,
            compact_query_bar,
        ]
        def _on_mode_switch(target_mode: str, ref_id: str | None, ref_image: str | None):
            return (
                *_mode_ui_updates(target_mode),
                _ref_status_html(ref_id, bool(ref_image), mode=target_mode),
            )

        mode_switch_outputs = [*mode_outputs, ref_status_html]
        mode_text_btn.click(
            fn=lambda r_id, r_img: _on_mode_switch(MODE_TEXT, r_id, r_img),
            inputs=[ref_id_state, ref_image_input],
            outputs=mode_switch_outputs,
            show_progress="hidden",
        )
        mode_image_btn.click(
            fn=lambda r_id, r_img: _on_mode_switch(MODE_IMAGE, r_id, r_img),
            inputs=[ref_id_state, ref_image_input],
            outputs=mode_switch_outputs,
            show_progress="hidden",
        )
        mode_comp_btn.click(
            fn=lambda r_id, r_img: _on_mode_switch(MODE_COMPOSED, r_id, r_img),
            inputs=[ref_id_state, ref_image_input],
            outputs=mode_switch_outputs,
            show_progress="hidden",
        )

        expand_query_btn.click(
            fn=on_expand_query,
            inputs=[mode_state],
            outputs=[upload_stage, image_search_btn_wrap, lambda_slider, compact_query_bar],
            show_progress="hidden",
        )

        loading_clear_outputs = [
            inspector_group,
            selected_preview,
            selected_info_html,
            grid_rating_style_html,
            initial_empty_html,
            main_gallery,
            loading_skeleton_html,
        ]

        search_lock_outputs = [
            mode_text_btn,
            mode_image_btn,
            mode_comp_btn,
            text_input,
            search_btn,
            ref_image_input,
            paste_btn,
            clear_ref_btn,
            image_search_btn,
            lambda_slider,
            expand_query_btn,
        ]

        search_outputs = [
            session_state,
            ref_id_state,
            refine_mode_state,
            help_open_state,
            grid_rating_style_html,
            upload_stage,
            compact_query_bar,
            compact_query_html,
            expand_query_btn,
            results_toolbar,
            toolbar_summary_html,
            refine_bar,
            refine_status_html,
            apply_refine_btn,
            inspector_group,
            selected_preview,
            selected_info_html,
            rel_btn,
            nonrel_btn,
            initial_empty_html,
            loading_skeleton_html,
            main_gallery,
            side_panel,
            broader_header_html,
            explore_gallery,
            load_more_explore_btn,
            help_status_html,
            help_save_btn,
            bookmarks_gallery,
            saved_header_html,
            help_toggle_btn,
            refine_help_toggle_btn,
            refine_toggle_btn,
            *search_lock_outputs,
        ]
        search_inputs = [
            mode_state,
            text_input,
            ref_image_input,
            lambda_slider,
            session_state,
            ref_id_state,
            refine_mode_state,
            help_open_state,
        ]

        search_btn.click(fn=on_start_loading, outputs=loading_clear_outputs, show_progress="hidden").then(
            fn=on_search, inputs=search_inputs, outputs=search_outputs, show_progress="hidden"
        )
        text_input.submit(fn=on_start_loading, outputs=loading_clear_outputs, show_progress="hidden").then(
            fn=on_search, inputs=search_inputs, outputs=search_outputs, show_progress="hidden"
        )
        image_search_btn.click(fn=on_start_loading, outputs=loading_clear_outputs, show_progress="hidden").then(
            fn=on_search, inputs=search_inputs, outputs=search_outputs, show_progress="hidden"
        )

        ref_image_input.input(
            fn=on_ref_upload,
            inputs=[ref_image_input],
            outputs=[ref_id_state, ref_status_html, clear_ref_btn],
            show_progress="hidden",
        )
        paste_btn.click(
            fn=on_paste_b64,
            inputs=[paste_payload],
            outputs=[ref_image_input, ref_id_state, ref_status_html, clear_ref_btn],
            js=PASTE_CLIPBOARD_JS,
            show_progress="hidden",
        )
        ref_image_input.clear(
            fn=on_clear_ref,
            outputs=[ref_image_input, ref_id_state, ref_status_html, clear_ref_btn],
            show_progress="hidden",
        )
        clear_ref_btn.click(
            fn=on_clear_ref,
            outputs=[ref_image_input, ref_id_state, ref_status_html, clear_ref_btn],
            show_progress="hidden",
        )

        refine_transition_outputs = [
            refine_mode_state,
            grid_rating_style_html,
            results_toolbar,
            refine_bar,
            refine_status_html,
            apply_refine_btn,
            rel_btn,
            nonrel_btn,
            refine_toggle_btn,
            *search_lock_outputs,
        ]
        refine_toggle_btn.click(
            fn=on_enter_refine_mode,
            inputs=[session_state, help_open_state],
            outputs=refine_transition_outputs,
            show_progress="hidden",
        )
        done_refine_btn.click(
            fn=on_exit_refine_mode,
            inputs=[session_state, help_open_state],
            outputs=refine_transition_outputs,
            show_progress="hidden",
        )

        help_toggle_outputs = [
            help_open_state,
            grid_rating_style_html,
            side_panel,
            help_toggle_btn,
            refine_help_toggle_btn,
        ]
        help_toggle_btn.click(
            fn=on_toggle_help_panel,
            inputs=[session_state, refine_mode_state, help_open_state],
            outputs=help_toggle_outputs,
            show_progress="hidden",
        )
        refine_help_toggle_btn.click(
            fn=on_toggle_help_panel,
            inputs=[session_state, refine_mode_state, help_open_state],
            outputs=help_toggle_outputs,
            show_progress="hidden",
        )
        close_help_btn.click(
            fn=on_close_help_panel,
            inputs=[session_state, refine_mode_state],
            outputs=help_toggle_outputs,
            show_progress="hidden",
        )

        select_outputs = [
            session_state,
            grid_rating_style_html,
            inspector_group,
            selected_preview,
            selected_info_html,
            rel_btn,
            nonrel_btn,
        ]
        main_gallery.select(
            fn=on_select_main,
            inputs=[session_state, refine_mode_state],
            outputs=select_outputs,
            show_progress="hidden",
        )
        explore_gallery.select(
            fn=on_select_explore_quick_vote,
            inputs=[session_state, refine_mode_state],
            outputs=[
                session_state,
                grid_rating_style_html,
                refine_status_html,
                apply_refine_btn,
                help_status_html,
                help_save_btn,
            ],
            show_progress="hidden",
        )
        load_more_explore_btn.click(
            fn=on_load_more_explore,
            inputs=[session_state, refine_mode_state],
            outputs=[
                session_state,
                grid_rating_style_html,
                broader_header_html,
                explore_gallery,
                load_more_explore_btn,
            ],
            show_progress="hidden",
        )
        help_save_btn.click(
            fn=on_save_help_feedback,
            inputs=[session_state, refine_mode_state],
            outputs=[
                help_open_state,
                side_panel,
                help_toggle_btn,
                refine_help_toggle_btn,
                *refine_transition_outputs,
            ],
            show_progress="hidden",
        )
        close_inspector_btn.click(
            fn=on_close_inspector,
            inputs=[session_state, refine_mode_state],
            outputs=[session_state, grid_rating_style_html, inspector_group, selected_preview, selected_info_html],
            show_progress="hidden",
        )

        zoom_outputs = [zoom_modal, zoom_image, zoom_caption_html]
        zoom_btn.click(
            fn=on_open_zoom,
            inputs=[session_state],
            outputs=zoom_outputs,
            show_progress="hidden",
        )
        saved_zoom_btn.click(
            fn=on_open_zoom,
            inputs=[session_state],
            outputs=zoom_outputs,
            show_progress="hidden",
        )
        close_zoom_btn.click(
            fn=on_close_zoom,
            outputs=zoom_outputs,
            show_progress="hidden",
        )

        judge_outputs = [
            session_state,
            grid_rating_style_html,
            selected_info_html,
            refine_status_html,
            apply_refine_btn,
            help_status_html,
            help_save_btn,
        ]
        rel_btn.click(
            fn=lambda s, rm: on_judge_toggle("relevant", s, rm),
            inputs=[session_state, refine_mode_state],
            outputs=judge_outputs,
            show_progress="hidden",
        )
        nonrel_btn.click(
            fn=lambda s, rm: on_judge_toggle("non_relevant", s, rm),
            inputs=[session_state, refine_mode_state],
            outputs=judge_outputs,
            show_progress="hidden",
        )

        bookmark_btn.click(
            fn=on_toggle_bookmark,
            inputs=[session_state, refine_mode_state],
            outputs=[session_state, grid_rating_style_html, selected_info_html, bookmarks_gallery, saved_header_html],
            show_progress="hidden",
        )

        use_ref_outputs = [
            session_state,
            ref_id_state,
            *mode_outputs,
            ref_image_input,
            ref_status_html,
            clear_ref_btn,
            top_tabs,
            refine_mode_state,
            grid_rating_style_html,
            results_toolbar,
            refine_bar,
            rel_btn,
            nonrel_btn,
            refine_toggle_btn,
            *search_lock_outputs,
        ]
        use_ref_btn.click(
            fn=on_use_as_reference,
            inputs=[session_state, ref_id_state],
            outputs=use_ref_outputs,
            show_progress="hidden",
        )
        saved_use_ref_btn.click(
            fn=on_use_as_reference,
            inputs=[session_state, ref_id_state],
            outputs=use_ref_outputs,
            show_progress="hidden",
        )

        apply_refine_btn.click(fn=on_start_loading, outputs=loading_clear_outputs, show_progress="hidden").then(
            fn=on_apply_refinement,
            inputs=[session_state, ref_id_state, refine_mode_state, help_open_state],
            outputs=search_outputs,
            show_progress="hidden",
        )
        reset_btn.click(fn=on_start_loading, outputs=loading_clear_outputs, show_progress="hidden").then(
            fn=on_reset_feedback,
            inputs=[session_state, ref_id_state, refine_mode_state, help_open_state],
            outputs=search_outputs,
            show_progress="hidden",
        )

        bookmarks_gallery.select(
            fn=on_select_saved,
            inputs=[session_state],
            outputs=[session_state, saved_inspector, saved_preview, saved_info_html],
            show_progress="hidden",
        )
        saved_remove_btn.click(
            fn=on_remove_saved,
            inputs=[session_state],
            outputs=[
                session_state,
                bookmarks_gallery,
                saved_header_html,
                saved_inspector,
                saved_preview,
                saved_info_html,
            ],
            show_progress="hidden",
        )

    return demo


def launch_demo(
    service: SearchEngineService,
    asset_root: Path | None = None,
    *,
    host: str = "0.0.0.0",
    port: int = 7860,
    share: bool = False,
) -> None:
    root = asset_root if asset_root is not None else get_asset_root()
    demo = build_demo(service)
    PASTE_DIR.mkdir(parents=True, exist_ok=True)
    allowed_paths = [
        str(root),
        str(get_data_dir(root)),
        str(ICONS_DIR),
        str(PROJECT_ROOT),
        str(PASTE_DIR),
    ]
    demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        allowed_paths=allowed_paths,
        theme=APP_THEME,
        css=APP_CSS,
    )


def create_service(
    asset_root: Path | None = None,
    model_id: str = MODEL_CONFIG.model_id,
    max_images: int | None = None,
) -> tuple[SearchEngineService, Path]:
    root = asset_root if asset_root is not None else get_asset_root()
    data_dir = get_data_dir(root)
    cache_dir = get_cache_dir(root)

    ensure_gallery_dataset(data_dir, expected_min_count=NLVR2_EXPECTED_MIN_COUNT)
    encoder = CLIPEncoder(model_id=model_id)
    gallery, status = GalleryIndex.load_or_build(
        cache_dir=cache_dir,
        data_dir=data_dir,
        encoder=encoder,
        max_images=max_images,
        batch_size=MODEL_CONFIG.batch_size,
    )
    print(f"[app] Service ready ({status}): {len(gallery)} images from {root}", flush=True)
    return SearchEngineService(encoder=encoder, gallery=gallery), root


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch CS419 Interactive Multimodal Image Search.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share URL.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host.")
    parser.add_argument("--port", type=int, default=7860, help="Server port.")
    parser.add_argument("--model-id", type=str, default=MODEL_CONFIG.model_id)
    parser.add_argument("--subset", type=int, default=None)
    args = parser.parse_args()

    service, root = create_service(model_id=args.model_id, max_images=args.subset)
    launch_demo(service, asset_root=root, host=args.host, port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
