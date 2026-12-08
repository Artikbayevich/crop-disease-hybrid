"""Gibrid model asosidagi Telegram-bot.

Ishga tushirish (hybrid_crop_disease papkasidan):
    pip install "python-telegram-bot>=21"
    set TELEGRAM_BOT_TOKEN=<@BotFather bergan token>        (PowerShell: $env:TELEGRAM_BOT_TOKEN="...")
    python bot\\bot.py --run runs\\hybrid_seg               (yoki yengil model: --run runs\\hybrid_lite_seg)

Foydalanuvchi barg suratini yuboradi -> U2-Net bilan barg ajratiladi -> gibrid model 3 ta eng ehtimoliy
tashxisni beradi -> Grad-CAM xaritasi va umumiy tavsiya yuboriladi.
"""
import argparse
import asyncio
import io
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.data import build_transforms          # noqa: E402
from core.segmentation import leaf_mask          # noqa: E402
from evaluate import load_run                    # noqa: E402
from gradcam import gradcam                      # noqa: E402
from disease_info import describe                # noqa: E402

from telegram import Update                      # noqa: E402
from telegram.constants import ChatAction        # noqa: E402
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters  # noqa: E402

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("bot")

MIN_CONF = 0.50  # bundan past ishonch - natija ishonchsiz

START_TEXT = (
    "Assalomu alaykum! Men ekin barglaridagi kasalliklarni suratdan aniqlayman.\n\n"
    "Bitta bargni yaqindan, yaxshi yorug'likda suratga olib yuboring. Men:\n"
    "• bargni fondan ajrataman,\n"
    "• kasallikni va ishonch darajasini aytaman,\n"
    "• model bargning qaysi joyiga qaraganini issiqlik xaritasida ko'rsataman.\n\n"
    "Hozircha 14 ekin bo'yicha 38 holat qo'llab-quvvatlanadi: /ekinlar\n"
    "Natija tavsiya xarakterida, yakuniy qaror uchun agronom bilan maslahatlashing."
)


class Diagnoser:
    def __init__(self, run):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ckpt = load_run(run, self.device)
        self.classes, self.size, self.segment = ckpt["classes"], ckpt["img_size"], ckpt["segment"]
        self.tf = build_transforms(False, self.size)
        log.info("Model: %s | qurilma: %s | segmentatsiya: %s", ckpt["model"], self.device, self.segment)

    def _segment(self, rgb, margin=0.06):
        mask = leaf_mask(rgb)
        if mask is None:
            return rgb, False
        out = rgb.copy(); out[mask == 0] = 0
        ys, xs = np.nonzero(mask); h, w = mask.shape
        dy, dx = int((ys.max() - ys.min()) * margin), int((xs.max() - xs.min()) * margin)
        return out[max(0, ys.min() - dy):min(h, ys.max() + dy + 1), max(0, xs.min() - dx):min(w, xs.max() + dx + 1)], True

    def __call__(self, image_bytes):
        t0 = time.perf_counter()
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB"))
        seg, found = self._segment(rgb) if self.segment else (rgb, True)
        x = self.tf(Image.fromarray(seg)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            prob = self.model(x).float().softmax(1)[0].cpu()
        top = torch.topk(prob, 3)
        cam, cls, _ = gradcam(self.model, x.clone().requires_grad_(True), target=int(top.indices[0]))
        shown = np.asarray(Image.fromarray(seg).resize((self.size, self.size)))
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
        overlay = np.concatenate([shown, (0.55 * shown + 0.45 * heat).astype(np.uint8)], axis=1)
        buf = io.BytesIO(); Image.fromarray(overlay).resize((2 * 448, 448)).save(buf, "JPEG", quality=90); buf.seek(0)
        preds = [(self.classes[int(i)], float(p)) for p, i in zip(top.values, top.indices)]
        return preds, found, buf, time.perf_counter() - t0


def format_answer(preds, found, seconds):
    (best, conf), alts = preds[0], preds[1:]
    name, advice = describe(best)
    lines = []
    if not found:
        lines.append("⚠️ Suratda barg aniq ajratilmadi, natija butun surat bo'yicha olindi.")
    if conf < MIN_CONF:
        lines.append(f"❓ Ishonch past ({conf*100:.0f}%). Bargni yaqinroqdan, soyasiz va bitta qilib qayta suratga oling.")
    lines += [f"🌿 Tashxis: *{name}*", f"Ishonch: {conf*100:.1f}%", "",
              "Boshqa ehtimollar:"] + [f"• {describe(c)[0]} — {p*100:.1f}%" for c, p in alts]
    lines += ["", f"📋 Tavsiya: {advice}", "", f"_Rasmda: chapda ajratilgan barg, o'ngda model e'tibor bergan joylar. "
              f"Qayta ishlash: {seconds:.1f} s._"]
    return "\n".join(lines)


async def start(update: Update, _):
    await update.message.reply_text(START_TEXT)


async def crops(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    dg: Diagnoser = ctx.bot_data["dg"]
    names = sorted({describe(c)[0] for c in dg.classes})
    await update.message.reply_text("Qo'llab-quvvatlanadigan holatlar:\n" + "\n".join("• " + n for n in names))


async def on_photo(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    dg: Diagnoser = ctx.bot_data["dg"]
    await update.message.chat.send_action(ChatAction.TYPING)
    if update.message.photo:
        tg_file = await update.message.photo[-1].get_file()
    else:  # rasm hujjat sifatida yuborilgan bo'lsa (siqilmagan sifat)
        tg_file = await update.message.document.get_file()
    data = bytes(await tg_file.download_as_bytearray())
    try:
        async with ctx.bot_data["lock"]:  # GPU'da bir vaqtda bitta so'rov
            preds, found, img, sec = await asyncio.to_thread(dg, data)
    except Exception:
        log.exception("Tashxisda xato")
        await update.message.reply_text("Kechirasiz, rasmni qayta ishlab bo'lmadi. Boshqa surat yuborib ko'ring.")
        return
    log.info("user=%s -> %s (%.2f) %.2fs", update.effective_user.id, preds[0][0], preds[0][1], sec)
    await update.message.reply_photo(img, caption=format_answer(preds, found, sec)[:1024], parse_mode="Markdown")


async def on_text(update: Update, _):
    await update.message.reply_text("Iltimos, kasallangan barg suratini yuboring. Yordam: /start")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/hybrid_seg", help="o'qitilgan model papkasi (best.pt)")
    a = p.parse_args()
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN o'rnatilmagan. @BotFather'dan token oling.")
    app = Application.builder().token(token).build()
    app.bot_data["dg"] = Diagnoser(a.run)
    app.bot_data["lock"] = asyncio.Lock()
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(CommandHandler("ekinlar", crops))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, on_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    log.info("Bot ishga tushdi")
    app.run_polling()


if __name__ == "__main__":
    main()
