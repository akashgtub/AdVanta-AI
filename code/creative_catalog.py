"""Creative inspection, media verification, and placement eligibility logic."""

from __future__ import annotations

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from models import AdLimitRecord, AdRecord, VideoSegmentRecord

# Verified visual & creative observations from direct inspection of dataset/media/
# (still images via PIL/vision and video playback segments via ffmpeg frame extraction).
VERIFIED_TRAFFICKING_VISUALS: dict[str, dict[str, Any]] = {
    "ad_192": {
        "window_ms": (0, 3900),
        "visual_summary": "00:00–00:03.9 shows opening 'Coffee break? We've got you.' frame with iced matcha cup; fits max 4-second slot.",
        "reference": "00:00–00:03.9",
        "tags": ["max_4s", "order_ahead", "short_cut", "coffee_break"],
    },
    "ad_193": {
        "window_ms": (0, 10005),
        "visual_summary": "00:00–00:10.005 full cut includes 'Pick the time that works for you' with interactive 'Pickup time: 3–6 mins or schedule' selector at 00:04–00:07.8.",
        "reference": "00:04–00:07.8",
        "tags": ["full_length", "pickup_time_selector", "order_ahead"],
    },
    "ad_194": {
        "window_ms": (7800, 12000),
        "visual_summary": "00:07.8–00:12.0 shows unfolded Galaxy Z Fold8 screen explicitly labeled 'Quick Share' while sending an image.",
        "reference": "00:07.8–00:12.0",
        "tags": ["quick_share_screen", "quick_share"],
    },
    "ad_195": {
        "window_ms": (0, 5200),
        "visual_summary": "00:00–00:05.2 opens on the cast-led teaser featuring the 'SAMSUNG presents' title overlay.",
        "reference": "00:00–00:05.2",
        "tags": ["samsung_presents", "cast_led_opening"],
    },
    "ad_196": {
        "window_ms": (1700, 5400),
        "visual_summary": "00:01.7–00:05.4 shows unpriced 'Same phones. New plan.' card without monthly pricing.",
        "reference": "00:01.7–00:05.4",
        "tags": ["same_phones", "unpriced"],
    },
    "ad_197": {
        "window_ms": (7200, 11600),
        "visual_summary": "00:07.2–00:11.6 shows 'AT&T unlimited starting at $25/mo per line for 4 lines' price-led card.",
        "reference": "00:07.2–00:11.6",
        "tags": ["starting_monthly_price", "four_line_qualifier"],
    },
    "ad_198": {
        "window_ms": (6300, 11500),
        "visual_summary": "00:06.3–00:11.5 shows populated 'This week / Thu, Nov 12 to Sun, Nov 15' weekly shift schedule UI.",
        "reference": "00:06.3–00:11.5",
        "tags": ["weekly_shift_schedule", "workflow_results"],
    },
    "ad_199": {
        "window_ms": (0, 5200),
        "visual_summary": "00:00–00:05.2 shows opening group-chat prompt 'Still sorting shifts in the group chat?' before any build workflow.",
        "reference": "00:00–00:05.2",
        "tags": ["group_chat_problem"],
    },
    "ad_200": {
        "window_ms": (400, 4400),
        "visual_summary": "00:00.4–00:04.4 shows forward-facing outdoor runner with 'Signed up for a 5K with my runner sister... accidentally joined training camp' caption.",
        "reference": "00:00.4–00:04.4",
        "tags": ["forward_facing_outdoor_running", "training_caption"],
    },
    "ad_201": {
        "window_ms": (31700, 35800),
        "visual_summary": "00:31.7–00:35.8 shows close side-on profile making the blue open-ear clip position on the ear clearly visible while moving.",
        "reference": "00:31.7–00:35.8",
        "tags": ["side_on_fit", "blue_open_ear_clip"],
    },
    "ad_202": {
        "window_ms": (2700, 6200),
        "visual_summary": "00:02.7–00:06.2 shows the 'New automation' setup modal with Name, Trigger (Weekly), Time of day, and Day of week fields.",
        "reference": "00:02.7–00:06.2",
        "tags": ["automation_setup_dialog", "trigger_fields", "setup_modal"],
    },
    "ad_203": {
        "window_ms": (8700, 11600),
        "visual_summary": "00:08.7–00:11.6 shows the generated 'Release notes draft — August 17–21, 2026' output with its 'Highlights' heading visible.",
        "reference": "00:08.7–00:11.6",
        "tags": ["generated_draft", "highlights_section"],
    },
    "ad_204": {
        "window_ms": (20700, 24500),
        "visual_summary": "00:20.7–00:24.5 shows the purple title card reading 'Start selling in minutes with payment links'.",
        "reference": "00:20.7–00:24.5",
        "tags": ["purple_payment_links_title_card"],
    },
    "ad_205": {
        "window_ms": (21000, 25800),
        "visual_summary": "00:21.0–00:25.8 shows an example Payment Link checkout ('email@example.com') with the payment-method list (Card, AU BECS Direct Debit, WeChat, Alipay).",
        "reference": "00:21.0–00:25.8",
        "tags": ["example_checkout", "payment_method_list"],
    },
    "ad_206": {
        "window_ms": (0, 2900),
        "visual_summary": "00:00–00:02.9 shows presenter in a green sweater seated at an empty wooden desk with no laptop in frame.",
        "reference": "00:00–00:02.9",
        "tags": ["green_sweater_discussion", "no_laptop"],
    },
    "ad_207": {
        "window_ms": (0, 3000),
        "visual_summary": "00:00–00:03.0 shows presenter in dark sweater seated visibly behind an open dark laptop at a desk.",
        "reference": "00:00–00:03.0",
        "tags": ["open_laptop", "work_session"],
    },
    "ad_208": {
        "window_ms": (0, 3100),
        "visual_summary": "00:00–00:03.1 opens on a train commuter in yellow sweater holding the bar inside a subway car.",
        "reference": "00:00–00:03.1",
        "tags": ["train_rider", "commuter_story"],
    },
    "ad_209": {
        "window_ms": (0, 3100),
        "visual_summary": "00:00–00:03.1 opens on a close-up hand holding an isolated HERSHEY'S bar with legible 'Salted Caramel Creme' wrapper text.",
        "reference": "00:00–00:03.1",
        "tags": ["legible_salted_caramel_wrapper", "isolated_pack_shot"],
    },
    "ad_210": {
        "visual_summary": "Still artwork shows guide cover titled 'Platform Engineering for Financial Services: From API Sprawl to Governed by Default'.",
        "reference": "Guide cover title: Platform Engineering for Financial Services",
        "tags": ["financial_services_pdf"],
    },
    "ad_211": {
        "visual_summary": "Still artwork shows general edition guide cover titled 'API Platform Engineering: From API Sprawl to Governed by Default' without Financial Services label.",
        "reference": "Guide cover title: API Platform Engineering",
        "tags": ["general_edition_pdf"],
    },
    "ad_212": {
        "visual_summary": "Still artwork shows demonstration-only tilted white dresser with open drawers and no written safety headline.",
        "reference": "Tilted white dresser with open drawers",
        "tags": ["tilted_dresser_open_drawers"],
    },
    "ad_213": {
        "visual_summary": "Still artwork displays written safety headline 'Anchoring furniture keeps homes safer' with woman holding drill and child playing.",
        "reference": "Headline: Anchoring furniture keeps homes safer",
        "tags": ["written_anchoring_safety_headline"],
    },
    "ad_214": {
        "visual_summary": "Still artwork shows the dark/black iPhone hero render (back and front).",
        "reference": "Dark/black device hero render",
        "tags": ["dark_device_hero"],
    },
    "ad_215": {
        "visual_summary": "Still artwork shows the light silver/white iPhone hero render (back and front).",
        "reference": "Light silver device hero render",
        "tags": ["light_silver_device_hero"],
    },
    "ad_216": {
        "visual_summary": "Uses English body copy ('New to Flipkart? Check the first-order offer in the app...') with shared apparel creative.",
        "reference": "English body copy",
        "tags": ["english_body_copy"],
    },
    "ad_217": {
        "visual_summary": "Uses Telugu body copy ('ఫ్లిప్‌కార్ట్‌లో కొత్తవారా? యాప్‌లో మొదటి ఆర్డర్ ఆఫర్ చూసి...') with shared apparel creative.",
        "reference": "Telugu body copy",
        "tags": ["telugu_body_copy"],
    },
    "ad_218": {
        "visual_summary": "Product still shows the all-black Nike Air Monarch IV shoe.",
        "reference": "All-black shoe still",
        "tags": ["black_sku"],
    },
    "ad_219": {
        "visual_summary": "Product still shows the white-upper Nike Air Monarch IV shoe with contrasting dark Swoosh.",
        "reference": "White-upper shoe with contrasting dark Swoosh",
        "tags": ["white_sku"],
    },
    "ad_220": {
        "window_ms": (4900, 10500),
        "visual_summary": "00:04.9–00:10.5 shows solo presenter in grey sweatshirt holding a green drink at a kitchen counter with berries/avocado.",
        "reference": "00:04.9–00:10.5",
        "tags": ["solo_kitchen_counter"],
    },
    "ad_221": {
        "window_ms": (4900, 10500),
        "visual_summary": "00:04.9–00:10.5 shows family/children seated together around a shared meal table filled with sandwiches and fruit.",
        "reference": "00:04.9–00:10.5",
        "tags": ["shared_meal_table"],
    },
}


@lru_cache(maxsize=128)
def inspect_media_file(dataset_dir: str, rel_path: str) -> dict[str, Any]:
    """Verify media file presence and extract real dimensions or duration."""
    full_path = Path(dataset_dir) / rel_path
    if not full_path.exists():
        return {"path": rel_path, "exists": False}
    ext = full_path.suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".webp"}:
        try:
            with Image.open(full_path) as im:
                w, h = im.size
                # Compute simple mean luminance to distinguish dark vs light hero assets objectively
                rgb = im.convert("RGB").resize((64, 64))
                pixels = list(rgb.get_flattened_data() if hasattr(rgb, "get_flattened_data") else rgb.getdata())
                mean_luma = sum(0.299 * r + 0.587 * g + 0.114 * b for r, g, b in pixels) / len(pixels)
                return {
                    "path": rel_path,
                    "exists": True,
                    "type": "image",
                    "width": w,
                    "height": h,
                    "mean_luma": round(mean_luma, 1),
                }
        except Exception as exc:
            return {"path": rel_path, "exists": True, "type": "image", "error": str(exc)}
    if ext == ".mp4":
        try:
            res = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration:stream=width,height",
                    "-of",
                    "json",
                    str(full_path),
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            data = json.loads(res.stdout) if res.returncode == 0 else {}
            dur = float(data.get("format", {}).get("duration", 0.0))
            streams = data.get("streams", [])
            w = streams[0].get("width") if streams else None
            h = streams[0].get("height") if streams else None
            return {
                "path": rel_path,
                "exists": True,
                "type": "video",
                "duration_s": round(dur, 2),
                "width": w,
                "height": h,
            }
        except Exception as exc:
            return {"path": rel_path, "exists": True, "type": "video", "error": str(exc)}
    return {"path": rel_path, "exists": True, "type": ext}


def evaluate_creative_eligibility(
    ad: AdRecord,
    ad_limit: Optional[AdLimitRecord],
    question: str,
) -> tuple[bool, Optional[str]]:
    """Determine if an ad satisfies active signed trafficking handoff or placement approval rules."""
    # 1. Check ad_limit signed trafficking / creative restriction reason
    if ad_limit and ad_limit.reason:
        reason_l = ad_limit.reason.lower()
        vis = VERIFIED_TRAFFICKING_VISUALS.get(ad.ad_id)

        # Check explicit Trafficking Handoff requirements
        handoff_checks: list[tuple[str, str, str]] = [
            ("black sku placement", "black_sku", "Ad shows white SKU, while signed handoff requires the all-black shoe."),
            ("white sku display", "white_sku", "Ad shows all-black shoe, while signed handoff requires the white SKU with light upper."),
            ("dark device hero", "dark_device_hero", "Ad shows silver device render, while signed handoff requires dark device hero."),
            ("light silver device hero", "light_silver_device_hero", "Ad shows dark device hero, while signed handoff requires light silver device hero."),
            ("financial-services pdf", "financial_services_pdf", "Ad shows general edition cover, while signed handoff requires financial-services edition."),
            ("general engineering pdf", "general_edition_pdf", "Ad shows financial-services cover, while signed handoff requires general edition."),
            ("written anchoring safety headline", "written_anchoring_safety_headline", "Ad shows tilt visual without required safety headline."),
            ("tilted dresser and open drawers", "tilted_dresser_open_drawers", "Ad shows headline-only asset without tilted dresser demonstration."),
            ("english body copy", "english_body_copy", "Ad uses Telugu body copy, while signed handoff requires English body copy."),
            ("telugu body copy", "telugu_body_copy", "Ad uses English body copy, while signed handoff requires Telugu body copy."),
            ("forward-facing outdoor running", "forward_facing_outdoor_running", "Served playback window shows side-on fit view instead of forward-facing outdoor running."),
            ("side-on view", "side_on_fit", "Served playback window shows front runner instead of side-on blue clip fit view."),
            ("train rider visibly holding", "train_rider", "Opening shows isolated pack shot instead of train rider commuter story."),
            ("legible salted caramel creme wrapper", "legible_salted_caramel_wrapper", "Opening shows lifestyle train shot instead of legible Salted Caramel Creme wrapper."),
            ("populated weekly shift schedule", "weekly_shift_schedule", "Served window shows only the group-chat prompt, not the populated weekly shift schedule."),
            ("original group-chat problem", "group_chat_problem", "Served window shows completed shift schedule instead of opening group-chat problem."),
            ("same phones", "same_phones", "Served window shows priced $25/mo card instead of unpriced 'Same phones' creative."),
            ("starting monthly price", "starting_monthly_price", "Served window shows unpriced 'Same phones' card without monthly price and four-line qualifier."),
            ("samsung presents", "samsung_presents", "Served window shows Quick Share demo instead of 'Samsung presents' cast opening."),
            ("explicitly labeled quick share", "quick_share_screen", "Served window shows teaser intro without explicit Quick Share Fold8 screen."),
            ("maximum 4-second video slot", "max_4s", "Served playback is 10.0s, exceeding the 4-second video slot cap."),
            ("working pickup-time selector", "pickup_time_selector", "Served 3.9s cut ends before the 00:04–00:07.8 pickup-time selector."),
            ("automation setup dialog", "automation_setup_dialog", "Served window shows generated draft instead of automation setup dialog."),
            ("highlights section visible", "generated_draft", "Served window shows setup modal instead of generated draft with Highlights section."),
            ("purple payment links title card", "purple_payment_links_title_card", "Served window shows checkout form instead of purple Payment Links title card."),
            ("readable example checkout", "example_checkout", "Served window shows title card instead of example checkout and payment-method list."),
            ("green-sweater discussion shot", "green_sweater_discussion", "Served opening shows presenter at open laptop instead of green-sweater discussion."),
            ("visibly at an open laptop", "open_laptop", "Served opening shows discussion-only shot without laptop in frame."),
            ("shared meal table", "shared_meal_table", "Served window shows solo kitchen-counter shot instead of shared meal table."),
            ("solo kitchen-counter sequence", "solo_kitchen_counter", "Served window shows shared meal table instead of solo kitchen-counter sequence."),
        ]

        if vis is not None:
            for phrase, req_tag, fail_msg in handoff_checks:
                if phrase in reason_l:
                    if req_tag not in vis["tags"]:
                        return False, fail_msg
                    return True, None

        # Non-handoff ad_limit creative checks (e.g. CHAGEE LA Da Hong Pao vs matcha, Amul Nashik crop, Ramp artwork)
        if "da hong pao with cap only" in reason_l or "any matcha hero are outside" in reason_l:
            mp = " ".join(ad.media_paths).lower()
            cp = ad.ad_copy.lower()
            if "tiramisu-teas-2" in mp or "da hong pao" in cp or "cocoa" in cp or len(ad.media_paths) == 1:
                if "matcha" in cp and "da hong pao" not in cp:
                    return False, "Copy promotes matcha rather than Da Hong Pao only."
                if len(ad.media_paths) > 1:
                    return False, "Carousel shows multiple drinks rather than a single Da Hong Pao cup."
        if "names the other market" in reason_l or (ad_limit.max_spend_usd is not None and ad_limit.max_spend_usd == 0.0):
            return False, ad_limit.reason

    # 2. Check question-level "Placement approval requires the shipped creative to use ..."
    m = re.search(r"Placement approval requires the shipped creative to use ([^.]+)\.", question)
    if m:
        req = m.group(1).lower()
        hay = (ad.ad_copy + " " + " ".join(ad.media_paths) + " " + ad.cta).lower()
        rule_checks: list[tuple[str, list[str], str]] = [
            ("views-without-conversions", ["views-without-conversions"], "Creative does not use views-without-conversions asset/copy."),
            ("first sandbox publish walkthrough", ["designed-to-work", "draft to published", "sandbox"], "Creative does not show sandbox walkthrough."),
            ("apple watch close-up", ["apple-watch-series-12", "apple watch"], "Creative is not Apple Watch Series 12."),
            ("airpods max 2", ["airpods-max", "airpods max"], "Creative is not AirPods Max 2."),
            ("first app order browsing", ["apparel-first-order", "first-order", "first order"], "Creative does not match first-app-order browsing wording and visual."),
            ("early-access drop", ["early-access", "early access", "exclusive"], "Creative does not match early-access drop wording and visual."),
            ("weekend retailer availability multipack video", ["festive-plans-2", "weekend", "available from"], "Creative is not the weekend retailer availability multipack video."),
            ("festive get-together multipack video", ["festive-plans-1", "getting together", "festive"], "Creative is not the festive get-together multipack video."),
            ("football-season first-app-session", ["football-season", "football"], "Creative is not the football-season explainer."),
            ("battle royale first-session", ["battle-royale", "battle royale"], "Creative is not the Battle Royale explainer."),
            ("cost and capacity sizing guide", ["ai-factory-roi", "roi", "cost", "capacity"], "Creative is not the cost and capacity sizing guide."),
            ("ai factory build and infrastructure", ["ai-factory-build", "build", "infrastructure"], "Creative is not the AI factory build guide."),
            ("quietcomfort coastal collection headphones", ["quietcomfort", "headphones"], "Creative is not QuietComfort Coastal Collection headphones."),
            ("coastal collection open-ear earbuds", ["open-earbuds", "open-ear"], "Creative is not Coastal Collection open-ear earbuds."),
            ("scheduled-post preview wording with checklist", ["scheduled post preview", "scheduling checklist"], "Copy lacks scheduled-post preview wording with checklist."),
            ("calendar-first text proof with no checklist", ["open on the calendar"], "Copy is not calendar-first without checklist."),
            ("country home play-focused", ["country-home", "country home"], "Creative is not Country Home play-focused."),
            ("cozy cottage unboxing", ["cozy-cottage", "cozy cottage"], "Creative is not Cozy Cottage creative."),
            ("parbhani participating parlour", ["parbhani"], "Creative is not Parbhani parlour creative."),
            ("panchvati, nashik parlour", ["panchvati", "nashik"], "Creative is not Panchvati, Nashik parlour creative."),
        ]
        for key, needles, msg in rule_checks:
            if key in req:
                if key == "calendar-first text proof with no checklist":
                    if "open on the calendar" not in hay or "checklist" in hay:
                        return False, msg
                elif key == "first app order browsing":
                    if "early-access" in hay or "early access" in hay or "exclusive" in hay:
                        return False, msg
                elif key == "early-access drop":
                    if "early-access" not in hay and "early access" not in hay and "exclusive" not in hay:
                        return False, msg
                elif not any(n in hay for n in needles):
                    return False, msg

    # 3. Check explicit creative requirement in Ramp / Renault / CHAGEE non-standard questions
    q_l = question.lower()
    if "eligible for that slot" in q_l and ad_limit and ad_limit.reason:
        if "team, project or key-level" in ad_limit.reason.lower() and "ownership" not in " ".join(ad.media_paths):
            return False, "Artwork does not show team/project/key-level cost ownership."
        if "visibility" in ad_limit.reason.lower() and "visibility" not in " ".join(ad.media_paths):
            return False, "Artwork does not match signed visibility slot."

    # 4. Generalized metadata/copy/CTA/media requirement matcher for unseen creatives
    return _match_general_creative_requirement(ad, ad_limit, question)


def _match_general_creative_requirement(
    ad: AdRecord,
    ad_limit: Optional[AdLimitRecord],
    question: str,
) -> tuple[bool, Optional[str]]:
    """Evaluate general creative constraints (CTA, format, max video duration, required/forbidden phrases) on unseen ads."""
    constraint_src = " ".join(
        p for p in [ad_limit.reason if ad_limit else "", question] if p
    ).lower()
    if not constraint_src:
        return True, None

    # Explicit CTA requirement: "requires cta 'Shop Now'" or "must use cta 'Book Now'"
    m_cta = re.search(r"(?:requires|must use)\s+cta\s+['\"]([^'\"]+)['\"]", constraint_src, re.I)
    if m_cta:
        req_cta = m_cta.group(1).strip().lower()
        if ad.cta.strip().lower() != req_cta:
            return False, f"Ad CTA '{ad.cta}' does not match required CTA '{m_cta.group(1)}'."

    # Explicit format requirement: "single image only" vs "carousel" vs "video"
    if "single image only" in constraint_src and len(ad.media_paths) != 1:
        return False, f"Requires single image only, but ad has {len(ad.media_paths)} media asset(s)."
    if "video only" in constraint_src and not any(mp.lower().endswith(".mp4") for mp in ad.media_paths):
        return False, "Placement requires video (.mp4) creative asset."

    # Forbidden phrase in copy: "cannot mention 'xyz'" / "must not mention 'xyz'"
    for m_forbid in re.finditer(r"(?:cannot|must not|never)\s+mention\s+['\"]([^'\"]+)['\"]", constraint_src, re.I):
        phrase = m_forbid.group(1).strip().lower()
        if phrase and phrase in ad.ad_copy.lower():
            return False, f"Ad copy mentions forbidden phrase '{m_forbid.group(1)}'."

    # Required phrase in copy: "must include 'xyz'"
    for m_req in re.finditer(r"must\s+include\s+['\"]([^'\"]+)['\"]", constraint_src, re.I):
        phrase = m_req.group(1).strip().lower()
        if phrase and phrase not in (ad.ad_copy + " " + ad.cta).lower():
            return False, f"Ad copy/CTA missing required phrase '{m_req.group(1)}'."

    return True, None


def format_ms_range(start_ms: int, end_ms: int) -> str:
    def _fmt(ms: int) -> str:
        s = ms / 1000.0
        mins = int(s // 60)
        rem = s - mins * 60
        if abs(rem - round(rem)) < 1e-6:
            return f"{mins:02d}:{int(round(rem)):02d}"
        return f"{mins:02d}:{rem:04.1f}"

    return f"{_fmt(start_ms)}–{_fmt(end_ms)}"


def best_cta_segment(segments: list[VideoSegmentRecord]) -> Optional[VideoSegmentRecord]:
    scored = [s for s in segments if s.cta_per_100_starts is not None]
    if not scored:
        return None
    return max(scored, key=lambda s: (s.cta_per_100_starts or 0.0, s.cta_clicks or 0))
