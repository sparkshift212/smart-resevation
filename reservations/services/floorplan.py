"""
floorplan.py  —  Smart Reserve Premium Floorplan Renderer  v2.1
================================================================
Visual polish over v2.0:
  • Softer semi-transparent fill (alpha 0.28 vs 0.42)
  • White-only thin border (1-2px), no heavy gold outline
  • Distant-table marker: small circle + dot instead of full overlay
  • Cleaner label: single line, smaller font, pill shape, no drop shadow spam
  • Label uses nudged (cx, cy) from postprocessor to avoid overlap
  • Pillow AA pass produces a softer, less garish look
"""

import cv2
import numpy as np
import os
import uuid

from django.conf import settings

try:
    from PIL import Image, ImageDraw, ImageFilter
    _PIL = True
except ImportError:
    _PIL = False


# ─── Colour palette ───────────────────────────────────────────────────────────
# Softer, desaturated greens for luxury feel

_FILL_BGR = {
    'round':       ( 60, 185,  90),
    'square':      ( 55, 180,  85),
    'rectangular': ( 50, 175,  80),
    'polygon':     ( 65, 190,  95),
    'default':     ( 50, 175,  80),
}

C_BORDER      = (210, 240, 210)   # Soft white-green border (very light)
C_TEXT        = (255, 255, 255)
C_BADGE_BG    = ( 20,  20,  28)   # Near-black with a hint of blue
C_DISTANT_DOT = (140, 200, 140)   # Muted green for distant markers

ALPHA_FILL        = 0.28   # Softer fill opacity (was 0.42)
BORDER_PX         = 1      # Thin clean border


class FloorplanGenerator:

    # ─── Public API ────────────────────────────────────────────────────────────

    def draw_premium_floorplan(self, image, tables):
        output = image.copy()

        # ── Pass 1: OpenCV fills ──────────────────────────────────────────────
        for t in tables:
            if t.get('distant', False):
                self._draw_distant_marker(output, t, image)
            else:
                pts   = self._resolve_pts(t, image)
                shape = t.get('shape', 'rectangular')
                self._draw_overlay(output, pts, shape)

        # ── Pass 2: Pillow AA softening (non-distant only) ────────────────────
        output = self._aa_pass(image, output, [t for t in tables if not t.get('distant')])

        # ── Pass 3: Labels ────────────────────────────────────────────────────
        for t in tables:
            cx = t.get('label_cx') or self._table_px_centroid(t, image)[0]
            cy = t.get('label_cy') or self._table_px_centroid(t, image)[1]
            self._draw_label(
                output, cx, cy,
                t.get('label', '?'),
                t.get('seats', 0),
                t.get('confidence', 0.0),
                t.get('distant', False),
            )

        return self._save(output)

    # ─── Polygon helpers ───────────────────────────────────────────────────────

    def _resolve_pts(self, table, image):
        h, w = image.shape[:2]
        poly  = table.get('polygon')
        if poly and len(poly) >= 3:
            return np.array(
                [[int(pt[0] / 100 * w), int(pt[1] / 100 * h)] for pt in poly],
                dtype=np.int32
            )
        x  = int(table.get('x', 0)      / 100 * w)
        y  = int(table.get('y', 0)      / 100 * h)
        bw = int(table.get('width', 5)  / 100 * w)
        bh = int(table.get('height', 5) / 100 * h)
        return np.array([[x, y], [x+bw, y], [x+bw, y+bh], [x, y+bh]], dtype=np.int32)

    def _table_px_centroid(self, table, image):
        h, w = image.shape[:2]
        pts  = self._resolve_pts(table, image)
        M    = cv2.moments(pts)
        if M['m00']:
            return int(M['m10'] / M['m00']), int(M['m01'] / M['m00'])
        return int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))

    def _centroid(self, pts):
        M = cv2.moments(pts)
        if M['m00']:
            return int(M['m10'] / M['m00']), int(M['m01'] / M['m00'])
        return int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))

    # ─── Full overlay ─────────────────────────────────────────────────────────

    def _draw_overlay(self, canvas, pts, shape):
        fill_bgr = _FILL_BGR.get(shape, _FILL_BGR['default'])

        # Semi-transparent fill
        layer = canvas.copy()
        if shape == 'round' and len(pts) >= 5:
            self._fill_ellipse(layer, pts, fill_bgr)
        else:
            cv2.fillPoly(layer, [pts], fill_bgr)
        cv2.addWeighted(layer, ALPHA_FILL, canvas, 1 - ALPHA_FILL, 0, canvas)

        # Thin clean border
        if shape == 'round' and len(pts) >= 5:
            self._border_ellipse(canvas, pts, C_BORDER, BORDER_PX)
        else:
            cv2.polylines(canvas, [pts], True, C_BORDER,
                          BORDER_PX, lineType=cv2.LINE_AA)

    def _fill_ellipse(self, canvas, pts, color):
        try:
            cv2.ellipse(canvas, cv2.fitEllipse(pts), color, -1)
        except Exception:
            (cx, cy), r = cv2.minEnclosingCircle(pts)
            cv2.circle(canvas, (int(cx), int(cy)), int(r), color, -1)

    def _border_ellipse(self, canvas, pts, color, thickness):
        try:
            cv2.ellipse(canvas, cv2.fitEllipse(pts), color,
                        thickness, lineType=cv2.LINE_AA)
        except Exception:
            (cx, cy), r = cv2.minEnclosingCircle(pts)
            cv2.circle(canvas, (int(cx), int(cy)), int(r), color,
                       thickness, lineType=cv2.LINE_AA)

    # ─── Distant / tiny table marker ─────────────────────────────────────────

    def _draw_distant_marker(self, canvas, table, image):
        """Very small tables: just a subtle circle + centre dot."""
        h, w = image.shape[:2]
        pts  = self._resolve_pts(table, image)
        cx, cy = self._centroid(pts)

        # Compute ~radius from bbox
        bw = int(table.get('width',  3) / 100 * w)
        bh = int(table.get('height', 3) / 100 * h)
        r  = max(6, (bw + bh) // 6)

        # Soft fill circle
        layer = canvas.copy()
        cv2.circle(layer, (cx, cy), r, _FILL_BGR['default'], -1)
        cv2.addWeighted(layer, 0.35, canvas, 0.65, 0, canvas)

        # Thin border ring
        cv2.circle(canvas, (cx, cy), r, C_DISTANT_DOT, 1, lineType=cv2.LINE_AA)
        # Centre dot
        cv2.circle(canvas, (cx, cy), 2, C_BORDER, -1, lineType=cv2.LINE_AA)

    # ─── Pillow AA pass ───────────────────────────────────────────────────────

    def _aa_pass(self, original, drawn, tables):
        if not _PIL or not tables:
            return drawn

        h, w   = original.shape[:2]
        scale  = 2
        canvas = Image.new('RGBA', (w * scale, h * scale), (0, 0, 0, 0))
        draw   = ImageDraw.Draw(canvas)

        for t in tables:
            pts   = self._resolve_pts(t, original)
            shape = t.get('shape', 'rectangular')
            fill_bgr   = _FILL_BGR.get(shape, _FILL_BGR['default'])
            # Softer fill: lower alpha
            fill_rgba  = (fill_bgr[2], fill_bgr[1], fill_bgr[0], int(255 * ALPHA_FILL))
            border_rgba = (210, 245, 210, 200)   # soft white-green

            scaled = [(int(x * scale), int(y * scale)) for x, y in pts]

            if shape == 'round' and len(pts) >= 5:
                try:
                    ellipse = cv2.fitEllipse(pts)
                    cx_, cy_ = ellipse[0]
                    ma, mb = ellipse[1][0] / 2, ellipse[1][1] / 2
                    box = [
                        (cx_ - ma) * scale, (cy_ - mb) * scale,
                        (cx_ + ma) * scale, (cy_ + mb) * scale
                    ]
                    draw.ellipse(box, fill=fill_rgba, outline=border_rgba,
                                 width=BORDER_PX * scale)
                    continue
                except Exception:
                    pass

            draw.polygon(scaled, fill=fill_rgba)
            closed = scaled + [scaled[0]]
            draw.line(closed, fill=border_rgba, width=BORDER_PX * scale)

        # Very subtle blur for softness
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=0.5 * scale))
        canvas = canvas.resize((w, h), Image.LANCZOS)

        base  = Image.fromarray(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)).convert('RGBA')
        comp  = Image.alpha_composite(base, canvas)
        result = np.array(comp.convert('RGB'))
        return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

    # ─── Label (pill shape, single line, small font) ──────────────────────────

    def _draw_label(self, img, cx, cy, label, seats, conf, distant=False):
        """
        Pill-shaped label:  T1  4S
        Distant tables get a smaller, more transparent pill.
        """
        font   = cv2.FONT_HERSHEY_SIMPLEX
        fs     = 0.32 if distant else 0.38
        thick  = 1
        text   = f"{label} · {seats}S" if not distant else label
        pad_x, pad_y = 5, 3

        (tw, th), _ = cv2.getTextSize(text, font, fs, thick)
        box_w = tw + pad_x * 2
        box_h = th + pad_y * 2

        h_img, w_img = img.shape[:2]
        bx = max(2, min(cx - box_w // 2, w_img - box_w - 2))
        by = max(2, cy - box_h - 10)
        if by < 2:
            by = cy + 10

        # Badge fill — semi-transparent
        badge = img.copy()
        alpha_badge = 0.72 if not distant else 0.45
        cv2.rectangle(badge,
                      (bx - 1, by - 1), (bx + box_w + 1, by + box_h + 1),
                      C_BADGE_BG, -1)
        cv2.addWeighted(badge, alpha_badge, img, 1 - alpha_badge, 0, img)

        # Confidence colour strip on left edge (2px)
        if conf > 0.75:
            strip_col = ( 80, 210, 100)
        elif conf > 0.50:
            strip_col = ( 50, 160, 220)
        else:
            strip_col = ( 80,  80, 200)
        cv2.rectangle(img, (bx, by), (bx + 2, by + box_h), strip_col, -1)

        # Text
        cv2.putText(img, text,
                    (bx + pad_x + 2, by + th + pad_y),
                    font, fs, C_TEXT, thick, lineType=cv2.LINE_AA)

    # ─── Save ─────────────────────────────────────────────────────────────────

    def _save(self, image):
        plan_dir = os.path.join(settings.MEDIA_ROOT, 'floorplans')
        os.makedirs(plan_dir, exist_ok=True)
        filename = f"floorplan_{uuid.uuid4().hex[:10]}.png"
        cv2.imwrite(os.path.join(plan_dir, filename), image)
        return f"{settings.MEDIA_URL.rstrip('/')}/floorplans/{filename}"
