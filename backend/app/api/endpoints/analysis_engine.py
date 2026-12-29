# app/api/endpoints/analysis_engine.py
# Core analysis logic: Groq, full_analysis pipeline, save helpers, direct price reply
import logging, httpx, json, asyncio, re
from typing import Optional
from datetime import datetime

from fastapi import HTTPException
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.db import db
from app.core.utils import detect_lang
from app.models.comment import CommentStatus
from app.api.endpoints.rules import get_all_active_rules, match_rule
from app.api.endpoints.prompts import (
    get_all_prompts, PROMPT_SYSTEM, PROMPT_DARIJA, PROMPT_FRENCH,
    PROMPT_COMPLAINT, PROMPT_ENCOURAGE, PROMPT_QUESTION, PROMPT_OTHER,
)
from app.api.endpoints.qa import match_qa
from app.api.endpoints.analysis_ml import (
    detect_price_question, extract_color_filter,
    COLOR_KEYWORDS, get_product_context, build_price_context,
)

logger = logging.getLogger(__name__)

GROQ_URL   = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_DELAY = 4

MIN_CONFIDENCE_TO_LEARN = 0.75
MAX_EXAMPLES_IN_PROMPT  = 6


class AnalysisResult(BaseModel):
    sentiment:       str
    sentiment_score: float
    classification:  str
    confidence:      float
    suggested_reply: str
    language:        str
    model_mode:      str = "groq"

class BulkRequest(BaseModel):
    limit:     int           = Field(20, ge=1, le=100)
    source:    Optional[str] = None
    reanalyze: bool          = False

class FeedbackRequest(BaseModel):
    """Retour opérateur sur une réponse — alimente les exemples few-shot."""
    comment_id:     str
    approved_reply: str
    sentiment:      Optional[str] = None
    classification: Optional[str] = None

class ExampleRequest(BaseModel):
    """Un exemple question → réponse ajouté manuellement (sans commentaire existant)."""
    text:           str            # la question / le commentaire
    reply:          str            # ta réponse parfaite en Darija ou FR
    sentiment:      str = "neutral"
    classification: str = "question"
    language:       str = "ar"     # ar | fr

class ExampleBulkRequest(BaseModel):
    """Plusieurs exemples en une seule requête."""
    examples: list[ExampleRequest]


def fallback_reply(classification: str, lang: str) -> str:
    """Réponse de secours — Darija ou Français uniquement."""
    replies = {
        "complaint": {
            "ar": "sama7na 🙏 Ba3tholek message privé bech n7elou el mochkla fi a9reb wa9t",
            "fr": "Nous vous présentons nos sincères excuses 🙏 Notre équipe vous contactera en message privé pour résoudre ce problème",
        },
        "question": {
            "ar": "Marhba! Ba3tholek el details fi message privé 💛 Taraji Store fi khedmtek dima",
            "fr": "Bonjour ! Nous vous répondrons en message privé avec tous les détails 💛 Taraji Store est à votre service",
        },
        "encouragement": {
            "ar": "",
            "fr": "Merci infiniment pour votre soutien 💛 Cela nous motive énormément 🔥 Taraji Store est honoré",
        },
        "other": {
            "ar": "",
            "fr": "Merci pour votre message 💛 Taraji Store est toujours à votre service 🔥",
        },
    }
    bucket = replies.get(classification, replies["other"])
    return bucket.get(lang, bucket["ar"])

async def get_few_shot_examples(lang: str) -> list:
    """Récupère les meilleurs exemples approuvés pour le few-shot."""
    return await db.db.analysis_examples.find({
        "lang":       lang,
        "confidence": {"$gte": MIN_CONFIDENCE_TO_LEARN},
    }).sort([("source", -1), ("confidence", -1)]).limit(MAX_EXAMPLES_IN_PROMPT).to_list(MAX_EXAMPLES_IN_PROMPT)


async def analyze_with_groq(text: str, product_context: str = "") -> AnalysisResult:
   
    lang     = detect_lang(text)
    examples = await get_few_shot_examples(lang)

    # Bloc few-shot depuis les exemples approuvés
    few_shot = ""
    if examples:
        lines = ["EXEMPLES APPROUVÉS (reproduire ce style) :"]
        for i, ex in enumerate(examples, 1):
            lines.append(f'\nExemple {i}: Client: "{ex["text"]}" → Réponse: "{ex["reply"]}"')
        few_shot = "\n".join(lines) + "\n\n---\n"

    # Chargement des prompts depuis MongoDB (ou valeurs par défaut)
    p = await get_all_prompts()

    lang_instruction = p[PROMPT_DARIJA] if lang == "ar" else p[PROMPT_FRENCH]
    cls_map = {
        "complaint":     p[PROMPT_COMPLAINT],
        "encouragement": p[PROMPT_ENCOURAGE],
        "question":      p[PROMPT_QUESTION],
        "other":         p[PROMPT_OTHER],
    }

    system_prompt = f"""REGLE ABSOLUE : Tu reponds UNIQUEMENT en {"DARIJA TUNISIENNE" if lang == "ar" else "FRANÇAIS"}. Toute reponse dans une autre langue est INTERDITE.
REGLE ABSOLUE : suggested_reply doit etre du TEXTE BRUT uniquement. INTERDIT : #, ##, ###, >>>, <<<, **, *, markdown, HTML, balises, formatage quelconque.

{p[PROMPT_SYSTEM]}
{lang_instruction}"""

    # Product context block — injected only when a product is linked
    product_block = ""
    if product_context:
        product_block = f"""
---
INFORMATIONS PRODUIT (utilise ces données pour répondre avec précision) :
{product_context}
---
"""

    user_prompt = f"""{few_shot}{product_block}MESSAGE CLIENT :
\"\"\"{text}\"\"\"

Analyse ce message et retourne ce JSON exact :
{{"sentiment":"positive|negative|neutral","sentiment_score":0.0-1.0,"classification":"complaint|encouragement|question|other","confidence":0.0-1.0,"suggested_reply":"ta réponse ici","language":"{lang}"}}

RÈGLES DE RÉPONSE :
- {"Darija tunisienne chaleureuse, expressions naturelles, 1-3 phrases, emojis 💛🔥" if lang == "ar" else "Français professionnel avec 'vous', 1-3 phrases, emojis 💛🔥"}
- INTERDIT : ne jamais dire "visitez notre site" ou "contactez-nous pour le prix" si le prix est disponible ci-dessus
- INTERDIT : ne jamais utiliser ###, >>>, <<<, ** ou tout autre formatage markdown dans suggested_reply
- Si le client demande le prix ET que le prix est fourni ci-dessus → cite le prix EXACT en TND directement dans la réponse (ex: "89.90 TND")
- Si le produit est ÉPUISÉ (stock=0) → dis clairement "épuisé" / "mafamach" et propose de contacter en MP pour restock
- Si le prix est connu → TOUJOURS l'inclure dans la réponse
- Si le client demande une taille → indique si elle est disponible ou épuisée
- Si le client demande une couleur → confirme si elle existe
- Si le client veut commander → donne le lien du produit
- Plainte → {cls_map["complaint"]}
- Encouragement → {cls_map["encouragement"]}
- Question → {cls_map["question"]}
- Autre → {cls_map["other"]}

⚠️ RAPPEL FINAL : suggested_reply doit être écrit UNIQUEMENT en {"DARIJA TUNISIENNE" if lang == "ar" else "FRANÇAIS"}. Texte brut uniquement, sans formatage.
RÉPONSE ({"DARIJA" if lang == "ar" else "FR"}) :"""

    async with httpx.AsyncClient(timeout=30) as client:
        res = await client.post(
            GROQ_URL,
            json={
                "model":    GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                "temperature": 0.3,
                "max_tokens":  350,
            },
            headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"}
        )

    if res.status_code != 200:
        error_detail = ""
        try:
            error_detail = res.json().get("error", {}).get("message", "")
        except Exception:
            error_detail = res.text[:200]
        raise HTTPException(502, detail=f"Erreur Groq {res.status_code}: {error_detail}")

    raw = res.json()["choices"][0]["message"]["content"].strip()
    raw = re.sub(r"```json|```", "", raw).strip()
    match = re.search(r'\{[^{}]*\}', raw, re.DOTALL)
    raw = match.group() if match else raw

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning(f"JSON invalide de Groq pour: {text[:60]}")
        data = {"sentiment": "neutral", "sentiment_score": 0.5, "classification": "other", "confidence": 0.5}

    cls   = data.get("classification", "other")
    reply = (data.get("suggested_reply") or "").strip()
    # Strip all formatting artifacts: ###, >>>, <<<, **, markdown, quotes, backslashes
    reply = re.sub(r'#{1,}', '', reply)          # remove all # chars
    reply = re.sub(r'>{1,}', '', reply)          # remove all > chars
    reply = re.sub(r'<{1,}', '', reply)          # remove all < chars
    reply = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', reply)  # **bold** → plain
    reply = re.sub(r'\s+', ' ', reply).strip()   # collapse extra spaces
    reply = reply.replace('"', '').replace("\\", "").strip()
    if not reply or len(reply) < 5:
        reply = fallback_reply(cls, lang)

    return AnalysisResult(
        sentiment=data.get("sentiment", "neutral"),
        sentiment_score=float(data.get("sentiment_score", 0.5)),
        classification=cls,
        confidence=float(data.get("confidence", 0.5)),
        suggested_reply=reply[:300],
        language=lang,
        model_mode="groq",
    )

async def save_result(doc: dict, result: AnalysisResult, analyzed_by: str = ""):
    """Sauvegarde le résultat dans MongoDB."""
    await db.db.comments.update_one(
        {"_id": doc["_id"]},
        {"$set": {
            "sentiment":       result.sentiment,
            "sentiment_score": result.sentiment_score,
            "classification":  result.classification,
            "confidence":      result.confidence,
            "suggested_reply": result.suggested_reply,
            "language":        result.language,
            "model_mode":      result.model_mode,
            "status":          CommentStatus.ANALYZED.value,
            "is_analyzed":     True,
            "analyzed_at":     datetime.utcnow(),
            "analyzed_by":     analyzed_by,
        }}
    )

async def save_learning_example(text: str, result: AnalysisResult, source: str = "auto"):
    """Sauvegarde un exemple haute confiance pour le few-shot futur."""
    if source == "auto" and result.confidence < MIN_CONFIDENCE_TO_LEARN:
        return
    existing = await db.db.analysis_examples.find_one({"text": text[:200]})
    if existing:
        if result.confidence > existing.get("confidence", 0):
            await db.db.analysis_examples.update_one(
                {"_id": existing["_id"]},
                {"$set": {"reply": result.suggested_reply, "confidence": result.confidence, "updated_at": datetime.utcnow()}}
            )
        return
    await db.db.analysis_examples.insert_one({
        "text":           text[:200],
        "reply":          result.suggested_reply,
        "sentiment":      result.sentiment,
        "classification": result.classification,
        "confidence":     result.confidence,
        "lang":           result.language,
        "source":         source,
        "created_at":     datetime.utcnow(),
    })

async def direct_price_reply(text: str, comment: dict | None = None) -> AnalysisResult | None:
   
    if not detect_price_question(text):
        return None

    # Try linked product first (from comment URL or parent post URL)
    products = []
    if comment:
        url = comment.get("product_url") or ""
        # Also check the parent post's product_url via post_url or source_url
        if not url:
            for field in ("post_url", "source_url"):
                post_ref = comment.get(field) or ""
                if post_ref:
                    post = await db.db.posts.find_one({
                        "$or": [{"post_url": post_ref}, {"_id": post_ref}]
                    })
                    if post:
                        url = post.get("product_url") or ""
                        if url:
                            break
        if url:
            p = await db.db.products.find_one({"product_url": url})
            if not p:
                from urllib.parse import urlparse
                path = urlparse(url).path.rstrip("/")
                slug = url.rstrip("/").split("/")[-1].lower()
                if path:
                    p = await db.db.products.find_one({
                        "$or": [
                            {"product_url": {"$regex": path.replace("/", "\\/"), "$options": "i"}},
                            {"product_url": {"$regex": slug[:20], "$options": "i"}},
                            {"name":        {"$regex": slug[:20], "$options": "i"}},
                        ]
                    })
            if p:
                products = [p]

    # Fall back — no linked product found for this comment/post
    if not products:
        lang = detect_lang(text)
        reply = (
            "Ba3tholek el prix fi message privé 💛 Taraji Store fi khedmtek"
            if lang != "fr" else
            "Nous vous enverrons le prix en message privé 💛 Taraji Store est à votre service"
        )
        return AnalysisResult(
            sentiment="neutral",
            sentiment_score=0.8,
            classification="question",
            confidence=0.9,
            suggested_reply=reply,
            language=lang,
            model_mode="rule_based",
        )

    lang          = detect_lang(text)
    color_filter  = extract_color_filter(text)
    lines         = []

    for p in products:  # all matching products
        name     = p.get("name", "")
        price    = p.get("price", 0)
        variants = p.get("variants", [])

        # Filter by color if mentioned
        filtered_variants = variants
        if color_filter:
            filtered_variants = [
                v for v in variants
                if any(c in v.get("color", "").lower()
                       for c in COLOR_KEYWORDS.get(color_filter, [color_filter]))
            ]
            if not filtered_variants:
                filtered_variants = variants  # fallback to all if no color match

        total_stock = sum(
            s.get("quantity", 0)
            for v in filtered_variants
            for s in v.get("sizes", [])
        )

        if price and price > 0 and total_stock > 0:
            lines.append(f"{name} : available {price:.2f} dt 💛")
        else:
            lines.append(f"{name} : out of stock ❌")

    if not lines:
        return None

    # Single product — more natural reply
    if len(lines) == 1:
        reply = lines[0]
    else:
        reply = "\n".join(lines)

    return AnalysisResult(
        sentiment="neutral",
        sentiment_score=0.8,
        classification="question",
        confidence=1.0,
        suggested_reply=reply,
        language=detect_lang(text),
        model_mode="rule_based",
    )


async def full_analysis(text: str, comment: dict | None = None) -> AnalysisResult:
  
  
    # Étape 0 : QA exact match — réponse instantanée depuis la base de données
    qa_match = await match_qa(text)
    if qa_match:
        await db.db.qa_answers.update_one(
            {"normalized": qa_match.get("normalized")},
            {"$inc": {"hit_count": 1}}
        )
        return AnalysisResult(
            sentiment=qa_match.get("sentiment", "neutral"),
            sentiment_score=0.99,
            classification=qa_match.get("classification", "question"),
            confidence=1.0,
            suggested_reply=qa_match.get("reply", ""),
            language=detect_lang(text),
            model_mode="rule_based",
        )

    # Étape 1 : règles manuelles
    rules   = await get_all_active_rules()
    lang    = detect_lang(text)
    matched = match_rule(text, rules, lang=lang)

    if matched:
        await db.db.reply_rules.update_one({"_id": matched["_id"]}, {"$inc": {"hit_count": 1}})
        return AnalysisResult(
            sentiment=matched.get("sentiment", "neutral"),
            sentiment_score=0.95,
            classification=matched.get("classification", "other"),
            confidence=1.0,
            suggested_reply=matched["reply"],
            language=lang,
            model_mode="rule_based",
        )

    # Étape 2 : réponse directe prix depuis la DB (pas de Groq)
    price_result = await direct_price_reply(text, comment)
    if price_result:
        return price_result

    # Étape 3 : Groq avec contexte produit
    product_context = await get_product_context(comment) if comment else ""

    # Étape 4 : si pas de contexte produit mais question de prix → chercher dans le catalogue
    if not product_context:
        product_context = await build_price_context(text)

    return await analyze_with_groq(text, product_context)
