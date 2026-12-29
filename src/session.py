"""Isolated per-user search, relevance feedback, exploration, and bookmark session state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from config import RETRIEVAL_CONFIG
from src.feedback import calibrate_modality_scale, rocchio_update
from src.retrieval import GalleryIndex, SearchResult, fuse_query, select_mmr_exploration

JudgmentLabel = Literal["relevant", "non_relevant"]


@dataclass
class SearchSession:
    """Per-user session state (stored in Gradio gr.State for strict isolation)."""

    query_text: str = ""
    query_image_id: str | None = None
    has_query_image: bool = False
    query_mode: str = ""
    lam: float = RETRIEVAL_CONFIG.default_lambda
    q0: np.ndarray | None = None
    q_current: np.ndarray | None = None
    judgments: dict[str, JudgmentLabel] = field(default_factory=dict)
    applied_judgments: dict[str, JudgmentLabel] = field(default_factory=dict)
    round_num: int = 0
    main_results: list[SearchResult] = field(default_factory=list)
    explore_results: list[SearchResult] = field(default_factory=list)
    explore_remaining_count: int = 0
    selected_image_id: str | None = None
    bookmarks: list[str] = field(default_factory=list)
    status_message: str = "Enter a text query and/or upload a reference image to begin searching."

    def _excluded_ids(self, include_judgments: bool = True) -> set[str]:
        excluded: set[str] = set()
        if include_judgments:
            # Exclude non-relevant judgments while keeping relevant-rated images visible
            excluded.update(
                img_id
                for img_id, lbl in self.judgments.items()
                if lbl == "non_relevant"
            )
        # Exclude exact reference image for composed queries when it is part of the gallery
        if self.query_mode == "composed" and self.query_image_id is not None:
            excluded.add(self.query_image_id)
        return excluded

    def _refresh_results(
        self,
        gallery: GalleryIndex,
        exclude_ids: set[str],
    ) -> None:
        if self.q_current is None:
            self.main_results = []
            self.explore_results = []
            self.explore_remaining_count = 0
            return

        ranked = gallery.search(self.q_current, top_k=None, exclude_ids=exclude_ids)
        self.main_results = ranked[: RETRIEVAL_CONFIG.main_top_k]

        # Keep Broader Matches focused on unjudged candidates from ranks 41-120
        judged_ids = set(self.applied_judgments.keys())
        explore_pool = [
            c
            for c in ranked[
                RETRIEVAL_CONFIG.explore_pool_start : RETRIEVAL_CONFIG.explore_pool_end
            ]
            if c.image_id not in judged_ids
        ]
        self.explore_results = select_mmr_exploration(
            query_vec=self.q_current,
            candidates=explore_pool,
            embeddings=gallery.embeddings,
            k=RETRIEVAL_CONFIG.explore_k,
            eta=RETRIEVAL_CONFIG.mmr_eta,
        )
        self.explore_remaining_count = max(0, len(explore_pool) - len(self.explore_results))

    def load_more_explore(
        self,
        gallery: GalleryIndex,
        batch_size: int = RETRIEVAL_CONFIG.explore_k,
    ) -> int:
        """Append up to batch_size additional diverse MMR candidates from ranks 41-120."""
        if self.q_current is None:
            self.explore_remaining_count = 0
            return 0

        # Use the same exclusions as the current search round (non-relevant judgments + ref image),
        # and filter out already-shown or already-judged items from the explore pool.
        base_excluded: set[str] = {
            img_id
            for img_id, lbl in self.applied_judgments.items()
            if lbl == "non_relevant"
        }
        if self.query_mode == "composed" and self.query_image_id is not None:
            base_excluded.add(self.query_image_id)

        ranked = gallery.search(self.q_current, top_k=None, exclude_ids=base_excluded)
        judged_ids = set(self.applied_judgments.keys())
        explore_pool = [
            c
            for c in ranked[
                RETRIEVAL_CONFIG.explore_pool_start : RETRIEVAL_CONFIG.explore_pool_end
            ]
            if c.image_id not in judged_ids
        ]
        already_shown = {r.image_id for r in self.explore_results}
        remaining_pool = [c for c in explore_pool if c.image_id not in already_shown]
        if not remaining_pool:
            self.explore_remaining_count = 0
            return 0

        more = select_mmr_exploration(
            query_vec=self.q_current,
            candidates=remaining_pool,
            embeddings=gallery.embeddings,
            k=batch_size,
            eta=RETRIEVAL_CONFIG.mmr_eta,
        )
        self.explore_results.extend(more)
        self.explore_remaining_count = max(0, len(remaining_pool) - len(more))
        return len(more)

    def start_query(
        self,
        gallery: GalleryIndex,
        text_vec: np.ndarray | None = None,
        image_vec: np.ndarray | None = None,
        lam: float = RETRIEVAL_CONFIG.default_lambda,
        query_text: str = "",
        query_image_id: str | None = None,
        query_mode_override: str | None = None,
    ) -> str:
        """Start a new query session. Clears prior judgments but preserves bookmarks."""
        if text_vec is None and image_vec is None:
            raise ValueError("Please enter a text query or provide a reference image.")

        q0 = fuse_query(text_vec=text_vec, image_vec=image_vec, lam=lam)

        if query_mode_override:
            mode = query_mode_override
        elif text_vec is not None and image_vec is not None:
            mode = "composed"
        elif text_vec is not None:
            mode = "text"
        else:
            mode = "image"

        self.query_text = query_text.strip()
        self.query_image_id = query_image_id
        self.has_query_image = image_vec is not None
        self.query_mode = mode
        self.lam = float(lam)
        self.q0 = q0.copy()
        self.q_current = q0.copy()
        self.judgments.clear()
        self.applied_judgments.clear()
        self.round_num = 0
        self.selected_image_id = None

        self._refresh_results(gallery, exclude_ids=self._excluded_ids(include_judgments=True))

        mode_label = {
            "text": f'Text search ("{self.query_text}")',
            "image": "Image search",
            "composed": f'Composed search (lambda={self.lam:.2f}, text="{self.query_text}")',
            "sketch": "Sketch search",
            "sketch+text": f'Sketch + text search (lambda={self.lam:.2f}, text="{self.query_text}")',
        }.get(mode, mode)
        self.status_message = (
            f"{mode_label} · Round 0 · {len(self.main_results)} main + "
            f"{len(self.explore_results)} exploration results."
        )
        return self.status_message

    def set_judgment(self, image_id: str, label: JudgmentLabel) -> str:
        """Mark an image as relevant or non-relevant (replaces any existing label)."""
        if label not in ("relevant", "non_relevant"):
            raise ValueError(f"Invalid judgment label: {label!r}")
        self.judgments[image_id] = label
        pos_cnt, neg_cnt = self.judgment_counts()
        nice = "Relevant" if label == "relevant" else "Not Relevant"
        self.status_message = f"Marked {image_id} as {nice} (+{pos_cnt} / -{neg_cnt})."
        return self.status_message

    def undo_judgment(self, image_id: str) -> str:
        """Remove a judgment for image_id if present."""
        if image_id in self.judgments:
            del self.judgments[image_id]
            pos_cnt, neg_cnt = self.judgment_counts()
            self.status_message = (
                f"Removed judgment for {image_id}. Judgments: +{pos_cnt} / -{neg_cnt}."
            )
        else:
            self.status_message = f"No judgment to undo for {image_id}."
        return self.status_message

    def judgment_counts(self) -> tuple[int, int]:
        pos = sum(1 for v in self.judgments.values() if v == "relevant")
        neg = sum(1 for v in self.judgments.values() if v == "non_relevant")
        return pos, neg

    def has_pending_judgments(self) -> bool:
        return self.judgments != self.applied_judgments

    def refine(self, gallery: GalleryIndex) -> str:
        """Apply cumulative Rocchio feedback anchored on q0 and re-search the gallery."""
        if self.q0 is None:
            self.status_message = "Run a search first before refining."
            return self.status_message

        if not self.has_pending_judgments():
            self.status_message = (
                f"No new or changed judgments since Round {self.round_num}; query unchanged."
            )
            return self.status_message

        pos_ids = [
            img_id
            for img_id, lbl in self.judgments.items()
            if lbl == "relevant" and gallery.has_image(img_id)
        ]
        neg_ids = [
            img_id
            for img_id, lbl in self.judgments.items()
            if lbl == "non_relevant" and gallery.has_image(img_id)
        ]

        pos_vecs = gallery.get_vectors(pos_ids) if pos_ids else None
        neg_vecs = gallery.get_vectors(neg_ids) if neg_ids else None

        pos_scale = (
            calibrate_modality_scale(self.q0, pos_vecs, gallery.embeddings)
            if pos_vecs is not None
            else 1.0
        )
        neg_scale = (
            calibrate_modality_scale(self.q0, neg_vecs, gallery.embeddings)
            if neg_vecs is not None
            else 1.0
        )

        self.q_current = rocchio_update(
            q0=self.q0,
            pos_vectors=pos_vecs,
            neg_vectors=neg_vecs,
            alpha=RETRIEVAL_CONFIG.rocchio_alpha,
            beta=RETRIEVAL_CONFIG.rocchio_beta * pos_scale,
            gamma=RETRIEVAL_CONFIG.rocchio_gamma * neg_scale,
        )
        self.applied_judgments = dict(self.judgments)
        self.round_num += 1
        self.selected_image_id = None

        self._refresh_results(gallery, exclude_ids=self._excluded_ids(include_judgments=True))

        self.status_message = (
            f"Refined query · Round {self.round_num} (+{len(pos_ids)} / -{len(neg_ids)} judged) · "
            f"{len(self.main_results)} main + {len(self.explore_results)} exploration results."
        )
        return self.status_message

    def reset_feedback(self, gallery: GalleryIndex) -> str:
        """Restore original q0 and clear all judgments while preserving bookmarks."""
        if self.q0 is None:
            self.judgments.clear()
            self.applied_judgments.clear()
            self.round_num = 0
            self.selected_image_id = None
            self.status_message = "No active query to reset."
            return self.status_message

        self.q_current = self.q0.copy()
        self.judgments.clear()
        self.applied_judgments.clear()
        self.round_num = 0
        self.selected_image_id = None
        self._refresh_results(gallery, exclude_ids=self._excluded_ids(include_judgments=True))

        self.status_message = (
            f"Reset to original query · Round 0 · Bookmarks preserved ({len(self.bookmarks)} saved)."
        )
        return self.status_message

    def toggle_bookmark(self, image_id: str) -> tuple[bool, str]:
        """Bookmark or unbookmark an image independently of relevance judgments."""
        if image_id in self.bookmarks:
            self.bookmarks.remove(image_id)
            self.status_message = (
                f"Removed {image_id} from Saved Collection ({len(self.bookmarks)} saved)."
            )
            return False, self.status_message
        self.bookmarks.append(image_id)
        self.status_message = (
            f"Saved {image_id} to Saved Collection ({len(self.bookmarks)} saved)."
        )
        return True, self.status_message

    def is_bookmarked(self, image_id: str) -> bool:
        return image_id in self.bookmarks
