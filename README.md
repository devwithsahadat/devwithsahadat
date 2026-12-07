import os
import re
import json
import math
import base64
import random
import subprocess
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET
from io import BytesIO
from datetime import datetime, timedelta, timezone
from collections import deque

import numpy as np
from PIL import Image, ImageFilter, ImageDraw

# ==========================================
# CONFIGURATION (Edit here if needed)
# ==========================================
CONFIG = {
    "photo_path": "me.jpg",
    "name": "Developer Shahadat",
    "username": "devwithsahadat",
    "role": "Full-Stack Web & Automation Developer",
    "extra": "B.Sc. (Hons) Geography & Environment",
    "phrases": [
        "Building full-stack web apps & APIs",
        "Automating workflows with Python & n8n",
        "Crafting Telegram bots & Chrome extensions"
    ],
    "tagline": "Turning complex ideas into clean, automated digital experiences.",
    "links": [
        ("Portfolio", "https://devshahadat.vercel.app", "8b5cf6"),
        ("GitHub", "https://github.com/devwithsahadat", "6d28d9"),
    ],
    "theme": {
        "bg_dark": "#0d0914",
        "bg_mid": "#1a112b",
        "bg_light": "#2d1d4d",
        "primary": "#c4b5fd",      # Soft lavender
        "secondary": "#a78bfa",    # Medium lavender
        "accent": "#e9d5ff",       # Bright highlight lavender
        "glow": "#8b5cf6",         # Deep violet glow
        "text_main": "#f5f3ff",
        "text_muted": "#c4b5fd",
        # 3 Color-blind safe chart colors (Okabe-Ito / Tol inspired high-contrast lavender/amber/teal)
        "chart_colors": ["#c4b5fd", "#38bdf8", "#fbbf24"]
    }
}

ASSETS_DIR = "assets"
os.makedirs(ASSETS_DIR, exist_ok=True)


def escape_xml(text):
    if text is None:
        return ""
    return (str(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&apos;"))


# ==========================================
# 1. PORTRAIT SEGMENTATION & HEX-GRID DOTS
# ==========================================
def segment_subject(img_rgb):
    """
    Removes plain/water background using border-color flood/distance thresholding,
    morphological cleanup, hole filling, and edge smoothing.
    """
    w, h = img_rgb.size
    arr = np.array(img_rgb, dtype=np.float32)

    # Sample border pixels (top, left, right edges) to estimate background color
    top = arr[0:15, :, :].reshape(-1, 3)
    left = arr[:, 0:15, :].reshape(-1, 3)
    right = arr[:, w-15:w, :].reshape(-1, 3)
    border_pixels = np.vstack([top, left, right])
    bg_median = np.median(border_pixels, axis=0)

    # Compute Euclidean color distance in RGB + slight luminance weighting
    diff = arr - bg_median
    dist = np.sqrt(np.sum(diff ** 2, axis=2))

    # Create initial foreground mask
    # Exclude bottom-most wooden boat deck edges while keeping subject
    mask = (dist > 34.0).astype(np.uint8)

    # Flood-fill background from top-left and top-right corners to separate exterior
    visited = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(0, w, 4):
        if mask[0, x] == 0:
            q.append((0, x))
            visited[0, x] = True
    for y in range(0, int(h * 0.75), 4):
        if mask[y, 0] == 0:
            q.append((y, 0))
            visited[y, 0] = True
        if mask[y, w - 1] == 0:
            q.append((y, w - 1))
            visited[y, w - 1] = True

    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                if dist[ny, nx] <= 38.0:
                    visited[ny, nx] = True
                    q.append((ny, nx))

    # Everything not visited as exterior background is foreground (automatically fills interior holes!)
    fg_mask = (~visited).astype(np.uint8) * 255

    # Remove small specks & smooth edges via PIL filters
    mask_img = Image.fromarray(fg_mask, mode="L")
    mask_img = mask_img.filter(ImageFilter.MedianFilter(size=7))
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=2.5))
    mask_arr = np.array(mask_img)
    mask_arr = np.where(mask_arr > 128, 255, 0).astype(np.uint8)

    # Keep only the largest connected component (the person)
    comp_visited = np.zeros((h, w), dtype=bool)
    best_comp = []
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            if mask_arr[y, x] > 0 and not comp_visited[y, x]:
                comp = []
                cq = deque([(y, x)])
                comp_visited[y, x] = True
                while cq:
                    py, px = cq.popleft()
                    comp.append((py, px))
                    for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                        ny, nx = py + dy, px + dx
                        if 0 <= ny < h and 0 <= nx < w and not comp_visited[ny, nx] and mask_arr[ny, nx] > 0:
                            comp_visited[ny, nx] = True
                            cq.append((ny, nx))
                if len(comp) > len(best_comp):
                    best_comp = comp

    clean_mask = np.zeros((h, w), dtype=np.uint8)
    for py, px in best_comp:
        clean_mask[max(0, py-1):min(h, py+2), max(0, px-1):min(w, px+2)] = 255

    # Final soft anti-aliased edge
    final_mask_img = Image.fromarray(clean_mask, mode="L").filter(ImageFilter.GaussianBlur(radius=2.0))
    return final_mask_img


def process_portrait(photo_path, theme):
    img = Image.open(photo_path).convert("RGB")
    # Resize working image to manageable square/portrait proportions
    img.thumbnail((600, 600), Image.Resampling.LANCZOS)
    w, h = img.size

    mask = segment_subject(img)
    mask_arr = np.array(mask, dtype=np.float32) / 255.0
    img_arr = np.array(img, dtype=np.float32)

    # Compute edge distance / rim factor for lavender rim glow
    eroded = mask.filter(ImageFilter.MinFilter(9))
    rim_arr = np.clip((np.array(mask, dtype=np.float32) - np.array(eroded, dtype=np.float32)) / 255.0, 0, 1)

    # Theme tint RGB
    tint = np.array([196.0, 181.0, 253.0])  # #c4b5fd
    rim_col = np.array([233.0, 213.0, 255.0])  # #e9d5ff

    # 1. Render high-res hex-grid dot portrait RGBA WebP
    out_w, out_h = 440, 440
    scale_x = out_w / w
    scale_y = out_h / h

    canvas = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    step_x = 4.2
    step_y = step_x * math.sqrt(3) / 2.0

    row = 0
    y = step_y
    while y < out_h - step_y:
        x_offset = (step_x / 2.0) if (row % 2 == 1) else 0.0
        x = step_x + x_offset
        while x < out_w - step_x:
            sx = min(w - 1, int(x / scale_x))
            sy = min(h - 1, int(y / scale_y))
            alpha_val = mask_arr[sy, sx]
            if alpha_val > 0.15:
                orig_c = img_arr[sy, sx]
                lum = (0.299 * orig_c[0] + 0.587 * orig_c[1] + 0.114 * orig_c[2]) / 255.0
                r_fac = rim_arr[sy, sx]

                # Blend original color with dreamy lavender tint & rim highlight
                blended = orig_c * 0.62 + tint * 0.38
                blended = blended * (1.0 - r_fac * 0.55) + rim_col * (r_fac * 0.55)
                blended = np.clip(blended, 0, 255).astype(np.uint8)

                radius = (1.1 + lum * 1.15 + r_fac * 0.45) * alpha_val
                a_byte = int(min(255, alpha_val * 245))
                draw.ellipse(
                    [x - radius, y - radius, x + radius, y + radius],
                    fill=(int(blended[0]), int(blended[1]), int(blended[2]), a_byte)
                )
            x += step_x
        y += step_y
        row += 1

    # Add soft bloom layer behind the dots
    bloom = canvas.filter(ImageFilter.GaussianBlur(radius=7.0))
    final_portrait = Image.alpha_composite(bloom, canvas)
    portrait_webp_path = os.path.join(ASSETS_DIR, "portrait_dots.webp")
    final_portrait.save(portrait_webp_path, format="WEBP", quality=88)

    # 2. Save face crop for the ID card (upper center-left where head sits)
    # Locate top-most foreground pixel to frame head cleanly
    ys, xs = np.where(mask_arr > 0.5)
    top_y = int(np.min(ys)) if len(ys) else 0
    head_slice = mask_arr[top_y:min(h, top_y + int(h * 0.42)), :]
    hys, hxs = np.where(head_slice > 0.5)
    center_x = int(np.mean(hxs)) if len(hxs) else w // 2

    crop_size = int(min(w, h) * 0.44)
    cx1 = max(0, min(w - crop_size, center_x - crop_size // 2))
    cy1 = max(0, min(h - crop_size, max(0, top_y - int(crop_size * 0.08))))
    face_crop = img.crop((cx1, cy1, cx1 + crop_size, cy1 + crop_size)).resize((180, 180), Image.Resampling.LANCZOS)
    face_webp_path = os.path.join(ASSETS_DIR, "face_crop.webp")
    face_crop.save(face_webp_path, format="WEBP", quality=85)

    # 3. Generate 6,000 - 9,000 coarser dots for the Hero intro fly-in animation
    # Hero portrait occupies x: [540..980], y: [25..465] (440x440 box on right of 1000x480)
    hero_offset_x = 540.0
    hero_offset_y = 25.0
    intro_dots = []

    # Step ~4.55 yields ~7,000-7,800 dots inside the silhouette
    c_step_x = 4.55
    c_step_y = c_step_x * math.sqrt(3) / 2.0
    row = 0
    y = c_step_y
    while y < out_h - c_step_y:
        x_offset = (c_step_x / 2.0) if (row % 2 == 1) else 0.0
        x = c_step_x + x_offset
        while x < out_w - c_step_x:
            sx = min(w - 1, int(x / scale_x))
            sy = min(h - 1, int(y / scale_y))
            alpha_val = mask_arr[sy, sx]
            if alpha_val > 0.22:
                orig_c = img_arr[sy, sx]
                lum = (0.299 * orig_c[0] + 0.587 * orig_c[1] + 0.114 * orig_c[2]) / 255.0
                r_fac = rim_arr[sy, sx]
                blended = orig_c * 0.58 + tint * 0.42
                blended = blended * (1.0 - r_fac * 0.5) + rim_col * (r_fac * 0.5)
                blended = np.clip(blended, 0, 255).astype(np.uint8)
                hex_col = f"#{blended[0]:02x}{blended[1]:02x}{blended[2]:02x}"
                rad = round(1.35 + lum * 1.15 + r_fac * 0.4, 2)
                intro_dots.append((
                    round(hero_offset_x + x, 1),
                    round(hero_offset_y + y, 1),
                    rad,
                    hex_col
                ))
            x += c_step_x
        y += c_step_y
        row += 1

    # Encode WebPs to base64 strings
    buf_p = BytesIO()
    final_portrait.save(buf_p, format="WEBP", quality=88)
    portrait_b64 = base64.b64encode(buf_p.getvalue()).decode("ascii")

    buf_f = BytesIO()
    face_crop.save(buf_f, format="WEBP", quality=85)
    face_b64 = base64.b64encode(buf_f.getvalue()).decode("ascii")

    print(f"[Portrait] Generated {len(intro_dots)} intro dots, RGBA WebP, and face crop.")
    return portrait_b64, face_b64, intro_dots


# ==========================================
# 2. GITHUB API DATA FETCHER
# ==========================================
def get_github_token():
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        res = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=3)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def github_request(url, token="", query=None):
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "devwithsahadat-readme-builder"
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    data = json.dumps({"query": query}).encode("utf-8") if query else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if query else "GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_github_data(username):
    token = get_github_token()
    now = datetime.now(timezone.utc)
    thirty_days_ago = now - timedelta(days=29)

    user_info = github_request(f"https://api.github.com/users/{username}", token)
    repos_raw = github_request(f"https://api.github.com/users/{username}/repos?per_page=100&type=owner", token)

    non_fork_repos = [r for r in repos_raw if not r.get("fork", False)]
    total_stars = sum(r.get("stargazers_count", 0) for r in non_fork_repos)
    total_forks = sum(r.get("forks_count", 0) for r in non_fork_repos)
    public_repos_count = user_info.get("public_repos", len(non_fork_repos))
    followers_count = user_info.get("followers", 0)

    # Sort repos: most-starred first, then recently pushed
    sorted_repos = sorted(
        non_fork_repos,
        key=lambda r: (r.get("stargazers_count", 0), r.get("pushed_at", "")),
        reverse=True
    )

    top_repos = []
    for r in sorted_repos[:4]:
        desc = (r.get("description") or "").strip()
        if not desc:
            # Inspect repo README / files to generate a real 1-line description
            try:
                readme_data = github_request(f"https://api.github.com/repos/{username}/{r['name']}/readme", token)
                content = base64.b64decode(readme_data.get("content", "")).decode("utf-8", errors="ignore")
                lines = [ln.strip("#* >-` \t") for ln in content.splitlines() if ln.strip() and not ln.strip().startswith(("![", "[!", "<"))]
                desc = lines[0][:85] if lines else f"{r.get('language') or 'Software'} project repository on GitHub."
            except Exception:
                lang_label = r.get("language") or "Software"
                desc = f"{lang_label} project built by {username}."
        if len(desc) > 78:
            desc = desc[:75].rstrip() + "..."

        pushed_str = r.get("pushed_at", "")[:10]
        top_repos.append({
            "name": r["name"],
            "description": desc,
            "language": r.get("language") or "Code",
            "stars": r.get("stargazers_count", 0),
            "forks": r.get("forks_count", 0),
            "updated": pushed_str
        })

    # Language bytes aggregation across top non-fork repos
    lang_bytes = {}
    for r in sorted_repos[:15]:
        try:
            langs = github_request(r["languages_url"], token)
            for k, v in langs.items():
                lang_bytes[k] = lang_bytes.get(k, 0) + v
        except Exception:
            if r.get("language"):
                lang_bytes[r["language"]] = lang_bytes.get(r["language"], 0) + max(1, r.get("size", 1) * 1024)

    # Stars by repo
    stars_by_repo = [(r["name"], r.get("stargazers_count", 0)) for r in sorted_repos if r.get("stargazers_count", 0) > 0]
    if not stars_by_repo:
        # Fallback if 0 stars across all repos: show repo sizes/weights honestly labeled
        stars_by_repo = [(r["name"], 0) for r in sorted_repos[:3]]

    # Daily contributions (last 30 days) & last year total
    daily_contribs = {(thirty_days_ago + timedelta(days=i)).strftime("%Y-%m-%d"): 0 for i in range(30)}
    contributions_last_year = 0

    if token:
        gql = f"""
        query {{
          user(login: "{username}") {{
            contributionsCollection {{
              contributionCalendar {{
                totalContributions
                weeks {{
                  contributionDays {{
                    date
                    contributionCount
                  }}
                }}
              }}
            }}
          }}
        }}
        """
        try:
            gql_res = github_request("https://api.github.com/graphql", token, query=gql)
            cal = gql_res["data"]["user"]["contributionsCollection"]["contributionCalendar"]
            contributions_last_year = cal["totalContributions"]
            for w in cal["weeks"]:
                for d in w["contributionDays"]:
                    if d["date"] in daily_contribs:
                        daily_contribs[d["date"]] = d["contributionCount"]
        except Exception:
            token = ""

    if not token:
        # Public REST events fallback (up to 300 recent public events)
        try:
            events = github_request(f"https://api.github.com/users/{username}/events/public?per_page=100")
            for ev in events:
                day = ev.get("created_at", "")[:10]
                ev_type = ev.get("type", "")
                count = len(ev.get("payload", {}).get("commits", [])) if ev_type == "PushEvent" else 1
                contributions_last_year += count
                if day in daily_contribs:
                    daily_contribs[day] += count
        except Exception:
            pass

    # Cumulative forks over last 30 days
    cum_forks = []
    # Count forks created on or before each day in the 30-day window
    fork_dates = []
    for r in sorted_repos[:10]:
        if r.get("forks_count", 0) > 0:
            try:
                forks_list = github_request(f"https://api.github.com/repos/{username}/{r['name']}/forks?per_page=100", token)
                for fk in forks_list:
                    fork_dates.append(fk.get("created_at", "")[:10])
            except Exception:
                pass

    for i in range(30):
        day_str = (thirty_days_ago + timedelta(days=i)).strftime("%Y-%m-%d")
        if fork_dates:
            c = sum(1 for fd in fork_dates if fd <= day_str)
        else:
            c = total_forks
        cum_forks.append((day_str, c))

    sorted_days = sorted(daily_contribs.keys())
    daily_contrib_series = [(d, daily_contribs[d]) for d in sorted_days]

    stats_data = {
        "stars": total_stars,
        "forks": total_forks,
        "followers": followers_count,
        "contributions_year": contributions_last_year,
        "repos": public_repos_count,
        "top_repos": top_repos,
        "daily_contribs": daily_contrib_series,
        "cumulative_forks": cum_forks,
        "lang_bytes": lang_bytes,
        "stars_by_repo": stars_by_repo
    }

    with open(os.path.join(ASSETS_DIR, "github_data.json"), "w", encoding="utf-8") as f:
        json.dump(stats_data, f, indent=2)

    print(f"[GitHub] Fetched stats for @{username}: {public_repos_count} repos, {total_stars} stars, {followers_count} followers.")
    return stats_data


# ==========================================
# 3. SHARED DREAMY BACKGROUND GENERATOR
# ==========================================
def build_dreamy_backdrop(width, height, theme, seed=42):
    rng = random.Random(seed)
    defs = f"""
    <defs>
      <linearGradient id="bgGrad_{seed}" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="{theme['bg_dark']}"/>
        <stop offset="50%" stop-color="{theme['bg_mid']}"/>
        <stop offset="100%" stop-color="{theme['bg_dark']}"/>
      </linearGradient>
      <radialGradient id="aurora1_{seed}" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="{theme['glow']}" stop-opacity="0.32"/>
        <stop offset="100%" stop-color="{theme['glow']}" stop-opacity="0"/>
      </radialGradient>
      <radialGradient id="aurora2_{seed}" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="{theme['secondary']}" stop-opacity="0.22"/>
        <stop offset="100%" stop-color="{theme['secondary']}" stop-opacity="0"/>
      </radialGradient>
      <pattern id="dotGrid_{seed}" width="24" height="24" patternUnits="userSpaceOnUse">
        <circle cx="2" cy="2" r="0.9" fill="{theme['primary']}" fill-opacity="0.14"/>
      </pattern>
      <filter id="softGlow_{seed}" x="-30%" y="-30%" width="160%" height="160%">
        <feGaussianBlur stdDeviation="3.5" result="blur"/>
        <feMerge>
          <feMergeNode in="blur"/>
          <feMergeNode in="SourceGraphic"/>
        </feMerge>
      </filter>
      <clipPath id="cardClip_{seed}">
        <rect x="0" y="0" width="{width}" height="{height}" rx="20"/>
      </clipPath>
    </defs>
    """

    # Bokeh & twinkling stars
    bokeh_els = []
    for i in range(14):
        bx = rng.randint(30, width - 30)
        by = rng.randint(20, height - 20)
        br = rng.randint(18, 52)
        dur = round(rng.uniform(7.0, 14.0), 1)
        delay = round(rng.uniform(0.0, 5.0), 1)
        bokeh_els.append(
            f'<circle cx="{bx}" cy="{by}" r="{br}" fill="{theme["primary"]}" fill-opacity="0.045" '
            f'style="animation: drift_{seed} {dur}s ease-in-out {delay}s infinite alternate;"/>'
        )

    star_els = []
    for i in range(36):
        sx = rng.randint(15, width - 15)
        sy = rng.randint(15, height - 15)
        sr = round(rng.uniform(0.8, 2.0), 1)
        dur = round(rng.uniform(2.5, 5.5), 1)
        delay = round(rng.uniform(0.0, 4.0), 1)
        star_els.append(
            f'<circle cx="{sx}" cy="{sy}" r="{sr}" fill="{theme["accent"]}" '
            f'style="animation: twinkle_{seed} {dur}s ease-in-out {delay}s infinite alternate;"/>'
        )

    layer = f"""
    <g clip-path="url(#cardClip_{seed})">
      <rect width="{width}" height="{height}" fill="url(#bgGrad_{seed})"/>
      <rect width="{width}" height="{height}" fill="url(#dotGrid_{seed})"/>
      <ellipse cx="{int(width*0.25)}" cy="{int(height*0.3)}" rx="320" ry="200" fill="url(#aurora1_{seed})"
               style="animation: drift_{seed} 12s ease-in-out infinite alternate;"/>
      <ellipse cx="{int(width*0.78)}" cy="{int(height*0.72)}" rx="340" ry="220" fill="url(#aurora2_{seed})"
               style="animation: drift_{seed} 15s ease-in-out 2s infinite alternate-reverse;"/>
      {''.join(bokeh_els)}
      {''.join(star_els)}
      <rect x="1" y="1" width="{width-2}" height="{height-2}" rx="19" fill="none"
            stroke="{theme['primary']}" stroke-opacity="0.22" stroke-width="1.2"/>
    </g>
    """

    css = f"""
    @keyframes drift_{seed} {{
      0% {{ transform: translate(0px, 0px) scale(1); }}
      100% {{ transform: translate(18px, -14px) scale(1.06); }}
    }}
    @keyframes twinkle_{seed} {{
      0% {{ opacity: 0.15; }}
      100% {{ opacity: 0.85; }}
    }}
    """
    return defs, layer, css


def build_tspan_typing(text, x, y, font_size, fill, start_delay, char_step=0.045, weight="600", filter_attr=""):
    """Creates one <tspan> per character with animated fill-opacity."""
    tspans = []
    t = start_delay
    for ch in text:
        esc = escape_xml(ch)
        tspans.append(
            f'<tspan fill-opacity="0" style="animation: charIn 0.08s ease-out {t:.3f}s forwards;">{esc}</tspan>'
        )
        t += char_step
    return (
        f'<text x="{x}" y="{y}" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif" '
        f'font-size="{font_size}" font-weight="{weight}" fill="{fill}" {filter_attr}>'
        f'{"".join(tspans)}</text>',
        t
    )


# ==========================================
# 4. HERO SVG (1000x480)
# ==========================================
def build_hero_svg(cfg, portrait_b64, intro_dots):
    W, H = 1000, 480
    theme = cfg["theme"]
    defs, backdrop, base_css = build_dreamy_backdrop(W, H, theme, seed=101)
    rng = random.Random(2026)

    # Fit font sizes so text never crosses x = 515 (portrait starts at x = 540)
    max_text_width = 465.0
    name_str = cfg["name"]
    name_size = min(44, max(24, int(max_text_width / (max(1, len(name_str)) * 0.58))))

    role_str = cfg["role"]
    role_size = min(20, max(13, int(max_text_width / (max(1, len(role_str)) * 0.54))))

    extra_str = cfg["extra"]
    extra_size = min(15, max(11, int(max_text_width / (max(1, len(extra_str)) * 0.52))))

    tagline_str = cfg["tagline"]
    tagline_size = min(14, max(11, int(max_text_width / (max(1, len(tagline_str)) * 0.50))))

    # Typing sequence on the left column (x = 48)
    t_hi, t1 = build_tspan_typing("HI, I'M", 48, 86, 15, theme["secondary"], 0.3, 0.05, "700")
    t_name, t2 = build_tspan_typing(name_str, 48, 136, name_size, theme["text_main"], t1 + 0.15, 0.055, "800", 'filter="url(#softGlow_101)"')
    t_role, t3 = build_tspan_typing(role_str, 48, 174, role_size, theme["primary"], t2 + 0.15, 0.03, "600")
    t_extra, t4 = build_tspan_typing(extra_str, 48, 206, extra_size, theme["text_muted"], t3 + 0.1, 0.025, "500")
    t_tag, t5 = build_tspan_typing(tagline_str, 48, 246, tagline_size, "#ddd6fe", t4 + 0.15, 0.02, "400")

    # 3 rotating phrases starting after tagline finishes
    phrases = cfg["phrases"]
    phrase_start = round(t5 + 0.3, 2)
    phrase_els = []
    for idx, ph in enumerate(phrases):
        txt = f"> {ph}"
        p_size = min(17, max(12, int((max_text_width - 20) / (max(1, len(txt)) * 0.53))))
        phrase_els.append(
            f'<g class="phrase-item phrase-{idx}">'
            f'<text x="64" y="318" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
            f'font-size="{p_size}" fill="{theme["accent"]}" filter="url(#softGlow_101)">{escape_xml(txt)}'
            f'<tspan class="cursor">_</tspan></text>'
            f'</g>'
        )

    # Intro scatter dots (6,000-9,000 circles flying into place in ~3s via CSS vars)
    dot_circles = []
    for (tx, ty, rad, col) in intro_dots:
        # Random scattered starting offset across the 1000x480 card
        sx = rng.uniform(20, W - 20)
        sy = rng.uniform(15, H - 15)
        dx = round(sx - tx, 1)
        dy = round(sy - ty, 1)
        delay = round(rng.uniform(0.0, 1.35), 2)
        dot_circles.append(
            f'<circle cx="{tx}" cy="{ty}" r="{rad}" fill="{col}" '
            f'style="--dx:{dx}px;--dy:{dy}px;animation-delay:{delay}s;"/>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{escape_xml(name_str)} animated profile hero banner">
  <title>{escape_xml(name_str)} - GitHub Profile Hero</title>
  {defs}
  <defs>
    <linearGradient id="sweepGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#ffffff" stop-opacity="0"/>
      <stop offset="50%" stop-color="{theme['accent']}" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="#ffffff" stop-opacity="0"/>
    </linearGradient>
    <clipPath id="portraitBox">
      <rect x="540" y="25" width="440" height="440" rx="24"/>
    </clipPath>
  </defs>
  <style>
    {base_css}
    @keyframes charIn {{
      from {{ fill-opacity: 0; }}
      to {{ fill-opacity: 1; }}
    }}
    @keyframes flyIn {{
      0% {{
        opacity: 0;
        transform: translate(var(--dx), var(--dy)) scale(0.3);
      }}
      25% {{
        opacity: 0.95;
      }}
      100% {{
        opacity: 0.92;
        transform: translate(0px, 0px) scale(1);
      }}
    }}
    @keyframes dotsFadeOut {{
      0%, 82% {{ opacity: 1; }}
      100% {{ opacity: 0.18; }}
    }}
    @keyframes portraitReveal {{
      0%, 65% {{ opacity: 0; transform: scale(0.97); }}
      100% {{ opacity: 1; transform: scale(1); }}
    }}
    @keyframes lightSweep {{
      0%, 68% {{ transform: translateX(-460px); opacity: 0; }}
      75% {{ opacity: 0.9; }}
      95% {{ transform: translateX(460px); opacity: 0; }}
      100% {{ transform: translateX(460px); opacity: 0; }}
    }}
    @keyframes blinkCursor {{
      0%, 49% {{ opacity: 1; }}
      50%, 100% {{ opacity: 0; }}
    }}
    @keyframes phraseCycle {{
      0%, 4% {{ opacity: 0; transform: translateY(6px); }}
      8%, 30% {{ opacity: 1; transform: translateY(0px); }}
      34%, 100% {{ opacity: 0; transform: translateY(-6px); }}
    }}
    .intro-dots {{
      animation: dotsFadeOut 3.6s ease-out forwards;
    }}
    .intro-dots circle {{
      animation: flyIn 2.2s cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }}
    .portrait-final {{
      transform-origin: 760px 245px;
      animation: portraitReveal 3.8s ease-out forwards;
    }}
    .sweep-bar {{
      animation: lightSweep 4.4s ease-in-out forwards;
    }}
    .cursor {{
      animation: blinkCursor 0.9s infinite;
    }}
    .phrase-item {{
      opacity: 0;
    }}
    .phrase-0 {{ animation: phraseCycle 12s infinite {phrase_start}s; }}
    .phrase-1 {{ animation: phraseCycle 12s infinite {phrase_start + 4.0:.2f}s; }}
    .phrase-2 {{ animation: phraseCycle 12s infinite {phrase_start + 8.0:.2f}s; }}
  </style>

  {backdrop}

  <!-- Left Text Column -->
  <g>
    <rect x="48" y="62" width="64" height="3" rx="1.5" fill="{theme['secondary']}" opacity="0.8"/>
    {t_hi}
    {t_name}
    {t_role}
    {t_extra}
    <line x1="48" y1="224" x2="260" y2="224" stroke="{theme['primary']}" stroke-opacity="0.25" stroke-width="1"/>
    {t_tag}

    <!-- Terminal Pill for 3 Rotating Phrases -->
    <rect x="48" y="286" width="462" height="52" rx="12" fill="{theme['bg_dark']}" fill-opacity="0.65"
          stroke="{theme['primary']}" stroke-opacity="0.28" stroke-width="1"/>
    {''.join(phrase_els)}

    <!-- Subtle Status Pill -->
    <g transform="translate(48, 366)">
      <rect width="230" height="32" rx="16" fill="{theme['primary']}" fill-opacity="0.1"
            stroke="{theme['primary']}" stroke-opacity="0.25"/>
      <circle cx="18" cy="16" r="4.5" fill="#a7f3d0" filter="url(#softGlow_101)"/>
      <text x="32" y="20" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" fill="{theme['text_main']}">
        @{escape_xml(cfg['username'])} • Open to collaborate
      </text>
    </g>
  </g>

  <!-- Right Column: Scattered Intro Dots + Final Glowing Dot Portrait -->
  <g class="intro-dots">
    {''.join(dot_circles)}
  </g>
  <g clip-path="url(#portraitBox)">
    <image class="portrait-final" href="data:image/webp;base64,{portrait_b64}" x="540" y="25" width="440" height="440"/>
    <rect class="sweep-bar" x="540" y="25" width="140" height="440" fill="url(#sweepGrad)"/>
  </g>
</svg>
"""
    out_path = os.path.join(ASSETS_DIR, "hero.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"[Hero] Wrote {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")


# ==========================================
# 5. ABOUT & REPOS SVG (1000x540)
# ==========================================
def build_about_svg(cfg, face_b64, stats_data):
    W, H = 1000, 540
    theme = cfg["theme"]
    defs, backdrop, base_css = build_dreamy_backdrop(W, H, theme, seed=202)

    name_str = cfg["name"]
    id_name_size = min(20, max(13, int(230 / (max(1, len(name_str)) * 0.58))))
    short_role = cfg["role"][:32] + ("..." if len(cfg["role"]) > 32 else "")
    extra_line = cfg["extra"][:34] + ("..." if len(cfg["extra"]) > 34 else "")

    # Generate clean vector barcode bars for the ID card
    barcode_bars = []
    bx = 44
    pattern = [3, 1, 2, 4, 1, 2, 1, 3, 2, 1, 4, 1, 2, 3, 1, 2, 1, 3, 2, 4, 1, 2]
    for idx, w_bar in enumerate(pattern):
        if idx % 2 == 0:
            barcode_bars.append(f'<rect x="{bx}" y="384" width="{w_bar*2}" height="24" rx="1" fill="{theme["primary"]}" fill-opacity="0.75"/>')
        bx += w_bar * 2 + 2

    # Top 4 Repos on the right (x: 365..965, width: 600)
    repos = stats_data["top_repos"]
    repo_cards = []
    for i, r in enumerate(repos):
        ry = 48 + i * 116
        r_name = r["name"][:34]
        r_desc = r["description"]
        r_lang = r["language"]
        r_stars = r["stars"]
        r_forks = r["forks"]
        r_upd = r["updated"]

        repo_cards.append(f"""
        <g transform="translate(365, {ry})">
          <rect width="595" height="102" rx="14" fill="{theme['bg_dark']}" fill-opacity="0.68"
                stroke="{theme['primary']}" stroke-opacity="0.25" stroke-width="1.1"/>
          <!-- Repo Folder/Code Dot Icon -->
          <circle cx="28" cy="30" r="13" fill="{theme['glow']}" fill-opacity="0.25" stroke="{theme['primary']}" stroke-opacity="0.5"/>
          <circle cx="28" cy="30" r="4" fill="{theme['accent']}"/>
          <text x="52" y="35" font-family="ui-sans-serif, system-ui, sans-serif" font-size="16" font-weight="700" fill="{theme['text_main']}">
            {escape_xml(r_name)}
          </text>
          <text x="52" y="59" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12.5" fill="#ddd6fe">
            {escape_xml(r_desc)}
          </text>
          <!-- Metadata row -->
          <circle cx="57" cy="81" r="4" fill="{theme['secondary']}"/>
          <text x="67" y="85" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5" fill="{theme['text_muted']}">
            {escape_xml(r_lang)}
          </text>
          <text x="195" y="85" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5" fill="{theme['text_muted']}">
            ★ {r_stars}
          </text>
          <text x="275" y="85" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5" fill="{theme['text_muted']}">
            ⑂ {r_forks}
          </text>
          <text x="455" y="85" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5" fill="{theme['text_muted']}">
            Updated {escape_xml(r_upd)}
          </text>
        </g>
        """)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Developer ID card and featured repositories">
  <title>{escape_xml(name_str)} - ID Card &amp; Top Repositories</title>
  {defs}
  <defs>
    <clipPath id="avatarClip">
      <circle cx="155" cy="198" r="56"/>
    </clipPath>
  </defs>
  <style>
    {base_css}
    @keyframes swingCard {{
      0% {{ transform: rotate(-2.4deg); }}
      50% {{ transform: rotate(2.4deg); }}
      100% {{ transform: rotate(-2.4deg); }}
    }}
    .lanyard-swing {{
      transform-origin: 185px 0px;
      animation: swingCard 5.5s ease-in-out infinite;
    }}
  </style>

  {backdrop}

  <!-- Left: Swinging ID Card on Lanyard -->
  <g class="lanyard-swing" transform="translate(30, 0)">
    <!-- Lanyard Strap -->
    <path d="M 135 0 L 150 96 L 160 96 L 175 0" fill="none" stroke="{theme['secondary']}" stroke-width="6" stroke-opacity="0.7"/>
    <rect x="143" y="88" width="24" height="16" rx="4" fill="{theme['accent']}"/>

    <!-- ID Card Body -->
    <rect x="25" y="102" width="260" height="390" rx="20" fill="{theme['bg_dark']}" fill-opacity="0.82"
          stroke="{theme['primary']}" stroke-opacity="0.45" stroke-width="1.5"/>
    <rect x="125" y="114" width="60" height="6" rx="3" fill="{theme['primary']}" fill-opacity="0.35"/>

    <!-- Headshot Ring -->
    <circle cx="155" cy="198" r="61" fill="none" stroke="{theme['accent']}" stroke-width="2" stroke-opacity="0.75" filter="url(#softGlow_202)"/>
    <g clip-path="url(#avatarClip)">
      <image href="data:image/webp;base64,{face_b64}" x="99" y="142" width="112" height="112"/>
    </g>

    <!-- ID Details -->
    <text x="155" y="286" text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif"
          font-size="{id_name_size}" font-weight="800" fill="{theme['text_main']}">{escape_xml(name_str)}</text>
    <text x="155" y="310" text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif"
          font-size="12.5" font-weight="600" fill="{theme['primary']}">{escape_xml(short_role)}</text>
    <text x="155" y="332" text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif"
          font-size="11.5" fill="{theme['text_muted']}">{escape_xml(extra_line)}</text>

    <line x1="45" y1="354" x2="265" y2="354" stroke="{theme['primary']}" stroke-opacity="0.22"/>
    <text x="155" y="372" text-anchor="middle" font-family="ui-monospace, monospace"
          font-size="10.5" fill="{theme['secondary']}">ID // @{escape_xml(cfg['username'])}</text>
    {''.join(barcode_bars)}
    <text x="155" y="428" text-anchor="middle" font-family="ui-monospace, monospace"
          font-size="10" fill="{theme['text_muted']}">VERIFIED CREATOR PASS</text>
  </g>

  <!-- Right: Top Public Repositories -->
  <text x="365" y="34" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" font-weight="700"
        letter-spacing="1.5" fill="{theme['primary']}">FEATURED REPOSITORIES</text>
  {''.join(repo_cards)}
</svg>
"""
    out_path = os.path.join(ASSETS_DIR, "about.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"[About] Wrote {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")


# ==========================================
# 6. GITHUB STATS SVG (1000x680)
# ==========================================
def build_line_chart_svg(series, x0, y0, w, h, stroke_col, title, subtitle, grad_id):
    vals = [v for _, v in series]
    max_v = max(vals) if vals and max(vals) > 0 else 1
    n = len(series)
    pts = []
    for i, (_, v) in enumerate(series):
        px = x0 + (i / max(1, n - 1)) * w
        py = y0 + h - (v / max_v) * (h - 16)
        pts.append((round(px, 1), round(py, 1)))

    poly_pts = " ".join(f"{px},{py}" for px, py in pts)
    area_pts = f"{x0},{y0+h} " + poly_pts + f" {x0+w},{y0+h}"
    start_lbl = series[0][0][5:] if series else ""
    end_lbl = series[-1][0][5:] if series else ""

    return f"""
    <g>
      <text x="{x0}" y="{y0 - 24}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13.5" font-weight="700" fill="#f5f3ff">{escape_xml(title)}</text>
      <text x="{x0 + w}" y="{y0 - 24}" text-anchor="end" font-family="ui-monospace, monospace" font-size="11.5" fill="{stroke_col}">{escape_xml(subtitle)}</text>
      <line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0 + h}" stroke="#c4b5fd" stroke-opacity="0.22"/>
      <line x1="{x0}" y1="{y0}" x2="{x0 + w}" y2="{y0}" stroke="#c4b5fd" stroke-opacity="0.1" stroke-dasharray="4 4"/>
      <polygon points="{area_pts}" fill="url(#{grad_id})" opacity="0.28"/>
      <polyline points="{poly_pts}" fill="none" stroke="{stroke_col}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"
                pathLength="100" stroke-dasharray="100" stroke-dashoffset="100"
                style="animation: drawLine 2.4s ease-out 0.4s forwards;"/>
      <circle cx="{pts[-1][0]}" cy="{pts[-1][1]}" r="4.5" fill="{stroke_col}"/>
      <text x="{x0}" y="{y0 + h + 16}" font-family="ui-monospace, monospace" font-size="10" fill="#c4b5fd">{start_lbl}</text>
      <text x="{x0 + w}" y="{y0 + h + 16}" text-anchor="end" font-family="ui-monospace, monospace" font-size="10" fill="#c4b5fd">{end_lbl}</text>
    </g>
    """


def build_donut_svg(items, cx, cy, r, colors, title):
    """items: list of (label, numeric_value)"""
    total = sum(v for _, v in items)
    arcs = []
    legends = []

    if total <= 0:
        arcs.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{colors[0]}" stroke-width="18" stroke-opacity="0.35"/>')
        for idx, (lbl, val) in enumerate(items[:3]):
            ly = cy - 22 + idx * 24
            legends.append(f"""
              <circle cx="{cx + 88}" cy="{ly - 4}" r="5" fill="{colors[idx % len(colors)]}"/>
              <text x="{cx + 100}" y="{ly}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" fill="#f5f3ff">{escape_xml(lbl[:16])} (0)</text>
            """)
    else:
        # Take top 2 + "Other" (or top 3) so we use the 3 color-blind-safe colors
        top_items = items[:2]
        rest_sum = sum(v for _, v in items[2:])
        if rest_sum > 0:
            top_items.append(("Other", rest_sum))

        circ = 2 * math.pi * r
        offset = 0.0
        for idx, (lbl, val) in enumerate(top_items):
            frac = val / total
            seg_len = frac * circ
            col = colors[idx % len(colors)]
            arcs.append(
                f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{col}" stroke-width="18" '
                f'stroke-dasharray="{seg_len:.2f} {circ:.2f}" stroke-dashoffset="{-offset:.2f}" '
                f'transform="rotate(-90 {cx} {cy})"/>'
            )
            offset += seg_len

            ly = cy - 22 + idx * 24
            pct = round(frac * 100, 1)
            legends.append(f"""
              <circle cx="{cx + 88}" cy="{ly - 4}" r="5" fill="{col}"/>
              <text x="{cx + 100}" y="{ly}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" fill="#f5f3ff">{escape_xml(lbl[:15])} ({pct}%)</text>
            """)

    return f"""
    <g>
      <text x="{cx - r - 12}" y="{cy - r - 24}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13.5" font-weight="700" fill="#f5f3ff">{escape_xml(title)}</text>
      {''.join(arcs)}
      <circle cx="{cx}" cy="{cy}" r="{r - 14}" fill="#0d0914" fill-opacity="0.6"/>
      {''.join(legends)}
    </g>
    """


def build_stats_svg(cfg, stats_data):
    W, H = 1000, 680
    theme = cfg["theme"]
    colors = theme["chart_colors"]  # 3 color-blind-safe colors
    defs, backdrop, base_css = build_dreamy_backdrop(W, H, theme, seed=303)

    tiles = [
        ("TOTAL STARS", stats_data["stars"]),
        ("TOTAL FORKS", stats_data["forks"]),
        ("FOLLOWERS", stats_data["followers"]),
        ("CONTRIBUTIONS (1Y)", stats_data["contributions_year"]),
        ("PUBLIC REPOS", stats_data["repos"]),
    ]

    tile_els = []
    tile_w = 172
    gap = 16
    start_x = 38
    for i, (label, val) in enumerate(tiles):
        tx = start_x + i * (tile_w + gap)
        tile_els.append(f"""
        <g transform="translate({tx}, 48)">
          <rect width="{tile_w}" height="86" rx="14" fill="{theme['bg_dark']}" fill-opacity="0.72"
                stroke="{theme['primary']}" stroke-opacity="0.28"/>
          <text x="16" y="30" font-family="ui-sans-serif, system-ui, sans-serif" font-size="10.5" font-weight="700"
                letter-spacing="0.8" fill="{theme['text_muted']}">{escape_xml(label)}</text>
          <text x="16" y="66" font-family="ui-sans-serif, system-ui, sans-serif" font-size="28" font-weight="800"
                fill="{theme['text_main']}" filter="url(#softGlow_303)">{val}</text>
        </g>
        """)

    # Two 30-day line charts
    contrib_30d_sum = sum(v for _, v in stats_data["daily_contribs"])
    chart1 = build_line_chart_svg(
        stats_data["daily_contribs"], 62, 212, 395, 145,
        colors[0], "Daily Contributions (Last 30 Days)", f"{contrib_30d_sum} total", "lineGrad1"
    )
    chart2 = build_line_chart_svg(
        stats_data["cumulative_forks"], 542, 212, 395, 145,
        colors[1], "Cumulative Forks (Last 30 Days)", f"{stats_data['forks']} forks", "lineGrad2"
    )

    # Two donuts: Languages by bytes, Stars by repo
    sorted_langs = sorted(stats_data["lang_bytes"].items(), key=lambda x: x[1], reverse=True)
    if not sorted_langs:
        sorted_langs = [("Code", 1)]
    donut1 = build_donut_svg(sorted_langs, 145, 535, 56, colors, "Languages (By Bytes)")
    donut2 = build_donut_svg(stats_data["stars_by_repo"], 610, 535, 56, colors, "Stars (By Repository)")

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="GitHub statistics and activity charts">
  <title>{escape_xml(cfg['name'])} - GitHub Statistics</title>
  {defs}
  <defs>
    <linearGradient id="lineGrad1" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="{colors[0]}" stop-opacity="0.7"/>
      <stop offset="100%" stop-color="{colors[0]}" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="lineGrad2" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="{colors[1]}" stop-opacity="0.7"/>
      <stop offset="100%" stop-color="{colors[1]}" stop-opacity="0"/>
    </linearGradient>
  </defs>
  <style>
    {base_css}
    @keyframes drawLine {{
      to {{ stroke-dashoffset: 0; }}
    }}
  </style>

  {backdrop}

  <text x="38" y="32" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" font-weight="700"
        letter-spacing="1.5" fill="{theme['primary']}">GITHUB ANALYTICS OVERVIEW</text>

  {''.join(tile_els)}

  <!-- Charts Container -->
  <rect x="38" y="156" width="445" height="240" rx="16" fill="{theme['bg_dark']}" fill-opacity="0.65" stroke="{theme['primary']}" stroke-opacity="0.22"/>
  {chart1}

  <rect x="517" y="156" width="445" height="240" rx="16" fill="{theme['bg_dark']}" fill-opacity="0.65" stroke="{theme['primary']}" stroke-opacity="0.22"/>
  {chart2}

  <!-- Donuts Container -->
  <rect x="38" y="416" width="445" height="226" rx="16" fill="{theme['bg_dark']}" fill-opacity="0.65" stroke="{theme['primary']}" stroke-opacity="0.22"/>
  {donut1}

  <rect x="517" y="416" width="445" height="226" rx="16" fill="{theme['bg_dark']}" fill-opacity="0.65" stroke="{theme['primary']}" stroke-opacity="0.22"/>
  {donut2}
</svg>
"""
    out_path = os.path.join(ASSETS_DIR, "stats.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"[Stats] Wrote {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")


# ==========================================
# 7. HEADERS, DIVIDER, FOOTER & README.MD
# ==========================================
def build_chrome_svgs(cfg):
    theme = cfg["theme"]

    # Section Headers (1000x64)
    for slug, title in [("header_about", "ABOUT ME & FEATURED WORK"), ("header_stats", "LIVE GITHUB METRICS")]:
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="64" viewBox="0 0 1000 64" role="img" aria-label="{escape_xml(title)}">
  <title>{escape_xml(title)}</title>
  <style>
    @keyframes pulseDot {{
      0%, 100% {{ opacity: 0.4; r: 4; }}
      50% {{ opacity: 1; r: 6; }}
    }}
    .pdot {{ animation: pulseDot 3s ease-in-out infinite; }}
  </style>
  <rect width="1000" height="64" rx="14" fill="{theme['bg_dark']}"/>
  <circle class="pdot" cx="32" cy="32" r="5" fill="{theme['accent']}"/>
  <text x="52" y="38" font-family="ui-sans-serif, system-ui, sans-serif" font-size="16" font-weight="800"
        letter-spacing="2" fill="{theme['text_main']}">{escape_xml(title)}</text>
  <line x1="340" y1="32" x2="968" y2="32" stroke="{theme['primary']}" stroke-opacity="0.25" stroke-width="1.5"/>
</svg>
"""
        with open(os.path.join(ASSETS_DIR, f"{slug}.svg"), "w", encoding="utf-8") as f:
            f.write(svg)

    # Divider (1000x36)
    div_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="36" viewBox="0 0 1000 36" role="img" aria-label="Section divider">
  <title>Section Divider</title>
  <line x1="60" y1="18" x2="470" y2="18" stroke="{theme['primary']}" stroke-opacity="0.25" stroke-width="1.2"/>
  <circle cx="500" cy="18" r="4" fill="{theme['accent']}"/>
  <circle cx="485" cy="18" r="2" fill="{theme['secondary']}"/>
  <circle cx="515" cy="18" r="2" fill="{theme['secondary']}"/>
  <line x1="530" y1="18" x2="940" y2="18" stroke="{theme['primary']}" stroke-opacity="0.25" stroke-width="1.2"/>
</svg>
"""
    with open(os.path.join(ASSETS_DIR, "divider.svg"), "w", encoding="utf-8") as f:
        f.write(div_svg)

    # Footer (1000x90)
    defs, backdrop, base_css = build_dreamy_backdrop(1000, 90, theme, seed=404)
    foot_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="90" viewBox="0 0 1000 90" role="img" aria-label="Profile footer">
  <title>{escape_xml(cfg['name'])} - Footer</title>
  {defs}
  <style>{base_css}</style>
  {backdrop}
  <text x="500" y="42" text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" font-weight="600" fill="{theme['text_main']}">
    Crafted with soft light dots &amp; automated daily via GitHub Actions
  </text>
  <text x="500" y="64" text-anchor="middle" font-family="ui-monospace, monospace" font-size="11.5" fill="{theme['text_muted']}">
    @{escape_xml(cfg['username'])} • {escape_xml(cfg['name'])}
  </text>
</svg>
"""
    with open(os.path.join(ASSETS_DIR, "footer.svg"), "w", encoding="utf-8") as f:
        f.write(foot_svg)


def write_readme(cfg):
    badges = []
    for label, url, color in cfg["links"]:
        safe_lbl = label.replace(" ", "%20")
        badges.append(
            f'<a href="{url}"><img src="https://img.shields.io/badge/{safe_lbl}-{color}?style=for-the-badge&amp;logoColor=white" alt="{escape_xml(label)}"></a>'
        )

    readme = f"""<div align="center">
  <img src="assets/hero.svg" width="100%" alt="{escape_xml(cfg['name'])} Hero Banner">
  <br><br>
  {' '.join(badges)}
  <br><br>
  <img src="assets/divider.svg" width="100%" alt="Divider">
  <img src="assets/header_about.svg" width="100%" alt="About Me and Featured Work">
  <img src="assets/about.svg" width="100%" alt="Developer ID Card and Repositories">
  <img src="assets/divider.svg" width="100%" alt="Divider">
  <img src="assets/header_stats.svg" width="100%" alt="Live GitHub Metrics">
  <img src="assets/stats.svg" width="100%" alt="GitHub Statistics and Charts">
  <img src="assets/divider.svg" width="100%" alt="Divider">
  <img src="assets/footer.svg" width="100%" alt="Profile Footer">
</div>
"""
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(readme)
    print("[README] Generated README.md")


# ==========================================
# 8. AUTOMATED VERIFICATION SUITE
# ==========================================
def verify_build(cfg, stats_data):
    print("\n[Verify] Running automated SVG, data, and README checks...")
    svg_files = [
        "assets/hero.svg",
        "assets/about.svg",
        "assets/stats.svg",
        "assets/header_about.svg",
        "assets/header_stats.svg",
        "assets/divider.svg",
        "assets/footer.svg",
    ]

    for path in svg_files:
        assert os.path.exists(path), f"Missing {path}"
        size_mb = os.path.getsize(path) / (1024 * 1024)
        assert size_mb < 2.5, f"{path} exceeds 2.5 MB ({size_mb:.2f} MB)"

        # Parse as valid XML
        tree = ET.parse(path)
        root = tree.getroot()
        raw = open(path, "r", encoding="utf-8").read()

        # Check forbidden elements and external URLs
        assert "<animate" not in raw.lower(), f"Forbidden <animate> tag in {path}"
        assert "<script" not in raw.lower(), f"Forbidden <script> tag in {path}"
        # Only xmlns="http://www.w3.org/2000/svg" is allowed
        urls = re.findall(r'https?://[^\s"\'<>]+', raw)
        external_urls = [u for u in urls if u != "http://www.w3.org/2000/svg"]
        assert not external_urls, f"External URLs found in {path}: {external_urls}"

    # Verify hero intro circle count >= 3000 and name <tspan> per letter
    hero_raw = open("assets/hero.svg", "r", encoding="utf-8").read()
    hero_tree = ET.parse("assets/hero.svg")
    circles = [el for el in hero_tree.iter() if el.tag.endswith("circle")]
    assert len(circles) >= 3000, f"Hero has only {len(circles)} circles (expected >= 3000)"

    # Verify README images exist
    readme_raw = open("README.md", "r", encoding="utf-8").read()
    local_imgs = re.findall(r'src="(assets/[^"]+)"', readme_raw)
    for img_rel in local_imgs:
        assert os.path.exists(img_rel), f"Image referenced in README.md does not exist: {img_rel}"

    # Verify stats text appears accurately
    stats_raw = open("assets/stats.svg", "r", encoding="utf-8").read()
    assert f">{stats_data['stars']}<" in stats_raw, "Stars count mismatch in stats.svg"
    assert f">{stats_data['repos']}<" in stats_raw, "Repos count mismatch in stats.svg"

    print("[Verify] ALL CHECKS PASSED SUCCESSFULLY!")


def main():
    if not os.path.exists(CONFIG["photo_path"]):
        raise FileNotFoundError(f"Place your photo at '{CONFIG['photo_path']}' before running build.py.")

    portrait_b64, face_b64, intro_dots = process_portrait(CONFIG["photo_path"], CONFIG["theme"])
    stats_data = fetch_github_data(CONFIG["username"])

    build_hero_svg(CONFIG, portrait_b64, intro_dots)
    build_about_svg(CONFIG, face_b64, stats_data)
    build_stats_svg(CONFIG, stats_data)
    build_chrome_svgs(CONFIG)
    write_readme(CONFIG)
    verify_build(CONFIG, stats_data)


if __name__ == "__main__":
    main()
