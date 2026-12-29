# app/api/endpoints/analysis.py
# FastAPI router — all /analysis/* endpoints
import logging, asyncio
from datetime import datetime

from fastapi import APIRouter, HTTPException, Depends
from bson import ObjectId
from bson.errors import InvalidId

from app.core.permissions import require_operator, require_admin
from app.core.db import db
from app.models.comment import CommentStatus

from app.api.endpoints.analysis_engine import (
    AnalysisResult, BulkRequest, FeedbackRequest,
    ExampleRequest, ExampleBulkRequest,
    full_analysis, save_result, save_learning_example,
    GROQ_DELAY,
)

router = APIRouter()
logger = logging.getLogger(__name__)


async def find_comment(comment_id: str):
    """Recherche un commentaire par ObjectId ou _id string."""
    try:
        doc = await db.db.comments.find_one({"_id": ObjectId(comment_id)})
    except (InvalidId, TypeError):
        doc = None
    return doc or await db.db.comments.find_one({"_id": comment_id})


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/analysis/comment/{comment_id}")
async def analyze_one(comment_id: str, current_user=Depends(require_operator)):
    """Analyse un seul commentaire avec contexte produit si disponible."""
    comment = await find_comment(comment_id)
    if not comment:
        raise HTTPException(404, detail="Commentaire introuvable")
    result = await full_analysis(comment["text"], comment=comment)
    await save_result(comment, result, analyzed_by=current_user["username"])
    await save_learning_example(comment["text"], result)
    return {"success": True, "comment_id": comment_id, "result": result}

@router.post("/analysis/bulk")
async def analyze_bulk(req: BulkRequest, current_user=Depends(require_operator)):
    """Analyse en lot les commentaires en attente."""
    query = {} if req.reanalyze else {"status": CommentStatus.PENDING.value}
    if req.source and req.source != "all":
        query["source"] = req.source

    comments = await db.db.comments.find(query).limit(req.limit).to_list(req.limit)
    if not comments:
        return {"success": True, "total_analyzed": 0, "message": "Aucun commentaire trouvé"}

    stats = {"positive": 0, "negative": 0, "neutral": 0, "errors": 0, "rule_based": 0}
    for comment in comments:
        try:
            result = await full_analysis(comment["text"], comment=comment)
            await save_result(comment, result, analyzed_by=current_user["username"])
            await save_learning_example(comment["text"], result)
            stats[result.sentiment] = stats.get(result.sentiment, 0) + 1
            if result.model_mode == "rule_based":
                stats["rule_based"] += 1
            else:
                await asyncio.sleep(GROQ_DELAY)
        except Exception as e:
            stats["errors"] += 1
            logger.error(f"Erreur analyse {comment['_id']}: {e}")

    return {"success": True, "total_analyzed": len(comments) - stats["errors"], "details": stats}

@router.post("/analysis/feedback")
async def submit_feedback(req: FeedbackRequest, current_user=Depends(require_operator)):
    """Opérateur approuve/corrige une réponse — sauvegardé pour le few-shot."""
    comment = await find_comment(req.comment_id)
    if not comment:
        raise HTTPException(404, detail="Commentaire introuvable")

    update = {
        "suggested_reply": req.approved_reply,
        "reply_approved":  True,
        "approved_by":     current_user["username"],
        "approved_at":     datetime.utcnow(),
        "status":          CommentStatus.REVIEWED.value,
    }
    if req.sentiment:      update["sentiment"]      = req.sentiment
    if req.classification: update["classification"] = req.classification
    await db.db.comments.update_one({"_id": comment["_id"]}, {"$set": update})

    # Sauvegarde comme exemple prioritaire (confidence=1.0)
    await db.db.analysis_examples.update_one(
        {"text": comment["text"][:200]},
        {"$set": {
            "text":           comment["text"][:200],
            "reply":          req.approved_reply,
            "sentiment":      req.sentiment or comment.get("sentiment", "neutral"),
            "classification": req.classification or comment.get("classification", "other"),
            "confidence":     1.0,
            "lang":           comment.get("language", "ar"),
            "source":         "operator_feedback",
            "approved_by":    current_user["username"],
            "created_at":     datetime.utcnow(),
        }},
        upsert=True
    )
    return {"success": True, "message": "Réponse approuvée et ajoutée aux exemples few-shot"}

@router.get("/analysis/debug-comment/{comment_id}")
async def debug_comment_product(comment_id: str, _=Depends(require_operator)):
    """
    Debug : affiche les champs product_url / post_url / source_url du commentaire
    et le produit trouvé (ou non) dans la DB.
    Utile pour diagnostiquer pourquoi 'prix' ne retourne pas le bon produit.
    """
    from bson.errors import InvalidId
    try:
        from bson import ObjectId
        comment = await db.db.comments.find_one({"_id": ObjectId(comment_id)})
    except (InvalidId, Exception):
        comment = await db.db.comments.find_one({"_id": comment_id})

    if not comment:
        raise HTTPException(404, detail="Commentaire introuvable")

    result = {
        "comment_id":   comment_id,
        "text":         comment.get("text", ""),
        "product_url":  comment.get("product_url"),
        "post_url":     comment.get("post_url"),
        "source_url":   comment.get("source_url"),
        "post_found":   None,
        "post_product_url": None,
        "product_found": None,
    }

    # Try to find parent post
    for field in ("post_url", "source_url"):
        ref = comment.get(field) or ""
        if ref:
            post = await db.db.posts.find_one(
                {"$or": [{"post_url": ref}, {"_id": ref}]},
                {"post_url": 1, "product_url": 1, "has_product": 1}
            )
            if post:
                result["post_found"]        = str(post.get("_id"))
                result["post_product_url"]  = post.get("product_url")
                break

    # Try to find product
    url = (comment.get("product_url")
           or result["post_product_url"]
           or "")
    if url:
        product = await db.db.products.find_one({"product_url": url}, {"name": 1, "price": 1})
        if not product:
            from urllib.parse import urlparse
            path = urlparse(url).path.rstrip("/")
            slug = url.rstrip("/").split("/")[-1].lower()
            product = await db.db.products.find_one({
                "$or": [
                    {"product_url": {"$regex": path.replace("/", "\\/"), "$options": "i"}},
                    {"product_url": {"$regex": slug[:20], "$options": "i"}},
                    {"name":        {"$regex": slug[:20], "$options": "i"}},
                ]
            }, {"name": 1, "price": 1})
        if product:
            result["product_found"] = {
                "name":  product.get("name"),
                "price": product.get("price"),
            }

    return result

@router.get("/analysis/stats")
async def get_stats(_=Depends(require_operator)):
    """Statistiques globales d'analyse."""
    total    = await db.db.comments.count_documents({})
    analyzed = await db.db.comments.count_documents({"status": CommentStatus.ANALYZED.value})
    pending  = await db.db.comments.count_documents({"status": CommentStatus.PENDING.value})
    reviewed = await db.db.comments.count_documents({"status": CommentStatus.REVIEWED.value})
    flagged  = await db.db.comments.count_documents({"status": CommentStatus.FLAGGED.value})
    spam     = await db.db.comments.count_documents({"status": CommentStatus.SPAM.value})
    positive = await db.db.comments.count_documents({"sentiment": "positive"})
    negative = await db.db.comments.count_documents({"sentiment": "negative"})
    neutral  = await db.db.comments.count_documents({"sentiment": "neutral"})
    pos_pct  = round(positive / analyzed * 100, 1) if analyzed else 0
    neg_pct  = round(negative / analyzed * 100, 1) if analyzed else 0
    return {
        "overview": {
            "total_comments": total,
            "total":          total,
            "analyzed":       analyzed,
            "pending":        pending,
            "reviewed":       reviewed,
            "flagged":        flagged,
            "spam":           spam,
            "analysis_rate":  f"{round(analyzed / total * 100, 1) if total else 0}%",
        },
        "sentiment": {
            "positive":         positive,
            "negative":         negative,
            "neutral":          neutral,
            "positive_percent": f"{pos_pct}%",
            "negative_percent": f"{neg_pct}%",
        },
        "classification": {
            c: await db.db.comments.count_documents({"classification": c})
            for c in ("complaint", "encouragement", "question", "other")
        },
        "few_shot_examples": await db.db.analysis_examples.count_documents({}),
    }

@router.post("/analysis/test")
async def test_groq(_=Depends(require_operator)):
    """Teste le pipeline sur 3 exemples (Darija + Français)."""
    tests = [
        "Ya raby 😍😍😍 Taraji Store 3andi",
        "Ma commande est en retard depuis 2 semaines !",
        "chhal el prix mte3 el jersey el jdid?",
    ]
    results = []
    for text in tests:
        r = await full_analysis(text)
        results.append({"text": text, "result": r.dict()})
    return {"success": True, "tests": results}

@router.post("/analysis/examples/add")
async def add_example(data: ExampleRequest, current_user=Depends(require_operator)):
    """
    Ajoute un exemple question → réponse manuellement.
    Cet exemple sera injecté dans les prochains appels Groq (few-shot).

    Exemple :
    {
      "text": "chhal el prix mte3 el jersey?",
      "reply": "Marhba! Ba3tholek el prix fi message privé 💛",
      "sentiment": "neutral",
      "classification": "question",
      "language": "ar"
    }
    """
    await db.db.analysis_examples.update_one(
        {"text": data.text[:200]},
        {"$set": {
            "text":           data.text[:200],
            "reply":          data.reply,
            "sentiment":      data.sentiment,
            "classification": data.classification,
            "confidence":     1.0,
            "lang":           data.language,
            "source":         "manual",
            "added_by":       current_user["username"],
            "created_at":     datetime.utcnow(),
        }},
        upsert=True
    )
    total = await db.db.analysis_examples.count_documents({})
    return {
        "success": True,
        "message": f"Exemple ajouté — {total} exemples au total dans la base few-shot",
        "preview": {"question": data.text[:80], "reply": data.reply[:80]},
    }

@router.post("/analysis/examples/bulk")
async def add_examples_bulk(data: ExampleBulkRequest, current_user=Depends(require_operator)):
    """
    Ajoute plusieurs exemples question → réponse en une seule requête.

    Exemple :
    {
      "examples": [
        {"text":  prix?", "reply": "Ba3tholek fi message privé 💛", "language": "ar"},
        {"text": "quel est le prix?", "reply": "Nous vous enverrons le prix en MP 💛", "language": "fr"},
        {"text": "3andkom XL?", "reply": "Marhba! 3andna barcha tailles 💛", "language": "ar", "classification": "question"}
      ]
    }
    """
    saved = 0
    for ex in data.examples:
        await db.db.analysis_examples.update_one(
            {"text": ex.text[:200]},
            {"$set": {
                "text":           ex.text[:200],
                "reply":          ex.reply,
                "sentiment":      ex.sentiment,
                "classification": ex.classification,
                "confidence":     1.0,
                "lang":           ex.language,
                "source":         "manual",
                "added_by":       current_user["username"],
                "created_at":     datetime.utcnow(),
            }},
            upsert=True
        )
        saved += 1

    total = await db.db.analysis_examples.count_documents({})
    return {"success": True, "saved": saved, "total_in_db": total}

@router.get("/analysis/examples")
async def list_examples(limit: int = 50, current_user=Depends(require_operator)):
    """Liste tous les exemples few-shot (manuels + approuvés)."""
    examples = await db.db.analysis_examples.find({}).sort("created_at", -1).limit(limit).to_list(limit)
    return {
        "total":    await db.db.analysis_examples.count_documents({}),
        "manual":   await db.db.analysis_examples.count_documents({"source": "manual"}),
        "approved": await db.db.analysis_examples.count_documents({"source": "operator_feedback"}),
        "auto":     await db.db.analysis_examples.count_documents({"source": "auto"}),
        "examples": [
            {
                "text":           e.get("text", ""),
                "reply":          e.get("reply", ""),
                "language":       e.get("lang", "ar"),
                "classification": e.get("classification"),
                "source":         e.get("source"),
                "added_by":       e.get("added_by", ""),
            }
            for e in examples
        ],
    }

@router.delete("/analysis/examples/delete")
async def delete_example(text: str, current_user=Depends(require_operator)):
    """Supprime un exemple par son texte."""
    result = await db.db.analysis_examples.delete_one({"text": text[:200]})
    if result.deleted_count == 0:
        raise HTTPException(404, detail="Exemple introuvable")
    return {"success": True, "message": "Exemple supprimé"}

@router.delete("/analysis/examples/reset")
async def reset_examples(_=Depends(require_admin)):
    """Supprime tous les exemples few-shot — réservé aux admins."""
    result = await db.db.analysis_examples.delete_many({})
    return {"success": True, "deleted": result.deleted_count}
