# app/api/endpoints/analysis_ml.py
# ML models loading + product/price context helpers
import logging, os
from typing import Optional

from app.core.db import db
from app.core.utils import detect_lang

logger = logging.getLogger(__name__)

_MODELS_DIR = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "ml", "models",
))

_ml_cache: dict = {}


def load_models() -> dict:
    global _ml_cache
    if _ml_cache:
        return _ml_cache

    try:
        import joblib

        files = {
            "vectorizer":   "tfidf_vectorizer.pkl",
            "svm_sent":     "svm_sentiment.pkl",
            "lr_sent":      "lr_sentiment.pkl",
            "le_sent":      "label_encoder_sent.pkl",
            "le_cls":       "label_encoder_cls.pkl",
            "svm_cls":      "svm_classification.pkl",
        }

        loaded = {}
        for key, fname in files.items():
            path = os.path.join(_MODELS_DIR, fname)
            if os.path.exists(path):
                loaded[key] = joblib.load(path)
                logger.info(f"ML model loaded: {fname}")
            else:
                logger.warning(f"ML model not found: {path}")

        if "vectorizer" in loaded and "svm_sent" in loaded:
            _ml_cache = loaded
            logger.info(f"ML models ready — {len(loaded)} fichiers chargés")
        else:
            logger.warning("Modèles ML incomplets — fallback Groq uniquement")
    except ImportError:
        logger.warning("joblib non installé — modèles ML non disponibles")
    except Exception as e:
        logger.error(f"Erreur chargement modèles ML : {e}")
    return _ml_cache


def predict_with_ml(text: str) -> Optional[dict]:
    """
    Prédit le sentiment et la classification avec les modèles sklearn locaux.
    Utilisé comme fallback si Groq est indisponible.

    Retourne None si les modèles ne sont pas chargés.
    """
    models = load_models()
    if not models or "vectorizer" not in models:
        return None

    try:
        vectorizer = models["vectorizer"]
        le_sent    = models["le_sent"]
        le_cls     = models["le_cls"]
        svm_sent   = models["svm_sent"]
        svm_cls    = models.get("svm_cls")

        X = vectorizer.transform([text])

        y_sent    = svm_sent.predict(X)[0]
        sentiment = le_sent.inverse_transform([y_sent])[0]

        classification = "other"
        if svm_cls:
            y_cls = svm_cls.predict(X)[0]
            classification = le_cls.inverse_transform([y_cls])[0]

        try:
            scores     = svm_sent.decision_function(X)[0]
            confidence = float(min(1.0, max(0.5, abs(max(scores)) / 2)))
        except Exception:
            confidence = 0.65

        return {
            "sentiment":      sentiment,
            "classification": classification,
            "confidence":     round(confidence, 3),
        }
    except Exception as e:
        logger.error(f"Erreur prédiction ML locale : {e}")
        return None


# Price / stock question keywords — Darija + French + Arabic + short forms
PRICE_KEYWORDS = [
    # Darija (latin)
    "9addech", "qaddech", "kadech", "bech9addech", "bkaddech",
    "thaman", "taman", "b9addech", "b kaddech",
    "9ach", "qach", "flouss", "flous", "b9ch", "b9ach",
    # French
    "combien", "quel prix", "le prix", "coute", "coût", "tarif",
    "c'est combien", "ca coute", "ça coûte", "cout",
    # Short / standalone
    "prix",
    # Arabic
    "قداش", "بقداش", 
    "بكم", "بكاش", "بقاش",
    "ثمن", "ثمنو", "ثمنه", "ثمنها",
    "سعر", "السعر", "سعره", "سعرها", "سعرو",
    "كم سعر", "كم ثمن", "كم يكلف", "يكلف قداش",
    "فلوس", "الفلوس",
]

# Color keywords to detect color-based product questions like "prix bleu"
COLOR_KEYWORDS = {
    "rouge":   ["rouge", "red", "a7mar", "ahmar", "أحمر", "حمرا"],
    "blanc":   ["blanc", "white", "abyad", "byad", "أبيض", "بيضا"],
    "noir":    ["noir", "black", "kahel", "k7el", "أسود", "كحلا"],
    "bleu":    ["bleu", "blue", "azraq", "zarq", "أزرق", "زرقا"],
    "jaune":   ["jaune", "yellow", "asfar", "أصفر", "صفرا"],
    "vert":    ["vert", "green", "akhdar", "أخضر", "خضرا"],
    "gris":    ["gris", "grey", "gray", "rmadi", "رمادي"],
}

PRODUCT_KEYWORDS = {
    "maillot domicile":        ["maillot domicile", "maillot dom", "domicile", "home kit", "maillot rouge", "maillot jaune"],
    "maillot exterieur":       ["maillot exterieur", "maillot ext", "exterieur", "away kit", "maillot blanc"],
    "maillot third":           ["maillot third", "third", "troisieme maillot", "3eme maillot"],
    "maillot enfant":          ["maillot enfant", "enfant", "kids", "petit", "sghar", "wlad", "tfl"],
    "survetement entrainement":["survetement", "survete", "jogging", "tracksuit", "survêtement", "tenue", "survit"],
    "short entrainement":      ["short", "pantalon court", "short entrainement"],
    "echarpe":                 ["echarpe", "écharpe", "scarf", "charpe", "lcherpa"],
    "casquette":               ["casquette", "cap", "chapeau", "kaskit"],
    "bonnet":                  ["bonnet", "beanie", "kofia"],
    "maillot":                 ["maillot", "jersey", "tricot", "9amija", "qamija"],
}

def detect_price_question(text: str) -> bool:
    """Returns True if the comment is asking about price."""
    t = text.lower().strip()
    # Single word "prix" alone = price question
    if t in ("prix", "قداش", "بكم", "سعر"):
        return True
    # "prix/قداش + color" pattern
    for color_variants in COLOR_KEYWORDS.values():
        for c in color_variants:
            if f"prix {c}" in t or f"{c} prix" in t:
                return True
            if f"قداش {c}" in t or f"{c} قداش" in t:
                return True
            if f"سعر {c}" in t or f"{c} سعر" in t:
                return True
    return any(kw in t for kw in PRICE_KEYWORDS)

def extract_product_keywords(text: str) -> list[str]:
    """Extract product name hints from the comment text."""
    t = text.lower()
    found = []
    for product_name, keywords in PRODUCT_KEYWORDS.items():
        if any(kw in t for kw in keywords):
            found.append(product_name)
    return found

def extract_color_filter(text: str) -> str | None:
    """Extract color mentioned in the comment, e.g. 'prix bleu' → 'bleu'"""
    t = text.lower()
    for color_name, variants in COLOR_KEYWORDS.items():
        if any(v in t for v in variants):
            return color_name
    return None

async def search_products_by_text(text: str) -> list[dict]:
    """
    Search products in MongoDB by keywords found in the comment.
    Returns a list of matching products.
    """
    hints = extract_product_keywords(text)
    if not hints:
        # No specific product mentioned — return all active products
        return await db.db.products.find({"is_active": True}).sort("category", 1).to_list(100)

    # Build OR query for all matched product name hints
    regex_list = [{"name": {"$regex": hint, "$options": "i"}} for hint in hints]
    return await db.db.products.find(
        {"$or": regex_list, "is_active": True}
    ).to_list(10)

async def build_price_context(text: str) -> str:
    """
    When a comment asks about price, fetch matching products and
    build a context block listing prices and stock status.
    Handles color-based queries like 'prix bleu'.
    """
    if not detect_price_question(text):
        return ""

    products = await search_products_by_text(text)
    if not products:
        return ""

    color_filter = extract_color_filter(text)

    lines = ["CATALOGUE PRODUITS (prix et stock actuels) :"]
    for p in products:
        name     = p.get("name", "")
        price    = p.get("price", 0)
        variants = p.get("variants", [])
        prod_url = p.get("product_url", "")

        # If a color was mentioned, only show matching variants
        if color_filter:
            variants = [
                v for v in variants
                if color_filter in v.get("color", "").lower()
                or any(c in v.get("color", "").lower() for c in COLOR_KEYWORDS.get(color_filter, []))
            ]

        total_stock = sum(
            s.get("quantity", 0)
            for v in variants
            for s in v.get("sizes", [])
        )

        if price and price > 0 and total_stock > 0:
            status = f"En stock ({total_stock} unites)"
        elif price and price > 0:
            status = "EPUISE"
        else:
            status = "EPUISE / INDISPONIBLE"

        lines.append(f"  • {name} → {price:.2f} TND | {status}")

        # Show color/size breakdown
        for v in (variants or p.get("variants", [])):
            color    = v.get("color", "")
            sizes    = v.get("sizes", [])
            in_stock = [s["size"] for s in sizes if s.get("quantity", 0) > 0]
            out_stk  = [s["size"] for s in sizes if s.get("quantity", 0) == 0]
            line = f"    Couleur {color}"
            if in_stock: line += f" | Dispo : {', '.join(in_stock)}"
            if out_stk:  line += f" | Epuise : {', '.join(out_stk)}"
            lines.append(line)

        if prod_url:
            lines.append(f"    Lien : {prod_url}")

    lines.append("")
    lines.append("REGLE ABSOLUE : Cite le prix EXACT en TND dans ta reponse. Ne dis JAMAIS 'visitez notre site' si le prix est disponible ci-dessus.")
    lines.append("REGLE : Si EPUISE, dis-le clairement et propose de contacter en MP pour restock.")

    return "\n".join(lines)


async def get_product_context(comment: dict) -> str:
    """
    Cherche le produit lié au commentaire (via product_url ou source_url)
    et retourne un bloc texte à injecter dans le prompt Groq.
    Retourne "" si aucun produit trouvé.
    """
    url = comment.get("product_url") or comment.get("source_url") or ""
    if not url:
        return ""

    # 1. Exact match
    product = await db.db.products.find_one({"product_url": url, "is_active": True})

    # 2. Path-based match (for tarajistore.com slugs)
    if not product:
        from urllib.parse import urlparse
        path = urlparse(url).path.rstrip("/")
        if path:
            product = await db.db.products.find_one({
                "product_url": {"$regex": path.replace("/", "\\/"), "$options": "i"},
                "is_active": True,
            })

    # 3. Slug match — extract last segment of tinyurl and try to match product name
    if not product:
        slug = url.rstrip("/").split("/")[-1].lower()
        if slug:
            product = await db.db.products.find_one({
                "$or": [
                    {"name":        {"$regex": slug[:20], "$options": "i"}},
                    {"product_url": {"$regex": slug[:20], "$options": "i"}},
                ],
                "is_active": True,
            })

    if not product:
        # No product found — still provide the link so AI can share it
        if url:
            return f"LIEN PRODUIT : {url}\n(Prix et détails non disponibles — diriger le client vers le lien)"
        return ""

    # Build compact product summary
    name     = product.get("name", "")
    price    = product.get("price", 0)
    brand    = product.get("brand", "")
    season   = product.get("season", "")
    desc     = (product.get("description") or "")[:200]
    variants = product.get("variants", [])
    prod_url = product.get("product_url") or url  # fallback to comment's url

    lines = [f"PRODUIT : {name}"]
    if brand:  lines.append(f"Marque : {brand}")
    if season: lines.append(f"Saison : {season}")

    # Price — 0 means out of stock / unavailable
    if price and price > 0:
        lines.append(f" Prix : {price:.2f} TND ← CITE CE PRIX DANS TA RÉPONSE")
    else:
        lines.append(f" STATUT : ÉPUISÉ / INDISPONIBLE (price=0)")

    if desc:   lines.append(f"Description : {desc}")

    # Colors + sizes + stock
    for v in variants:
        color     = v.get("color", "")
        sizes     = v.get("sizes", [])
        in_stock  = [s["size"] for s in sizes if s.get("quantity", 0) > 0]
        out_stock = [s["size"] for s in sizes if s.get("quantity", 0) == 0]
        total_qty = sum(s.get("quantity", 0) for s in sizes)

        line = f"  • {color} — stock : {total_qty}"
        if in_stock:  line += f" | Dispo : {', '.join(in_stock)}"
        if out_stock: line += f" | Épuisé : {', '.join(out_stock)}"
        lines.append(line)

    lines.append(f"Lien commande : {prod_url}")

    return "\n".join(lines)
