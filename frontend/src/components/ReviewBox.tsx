"use client";

import { useEffect, useState } from "react";

import { fetchReview } from "@/lib/api";
import { evidenceLabel, REVIEW_CATEGORY_LABEL } from "@/lib/review";
import type { ReviewFinding, ReviewResult, ReviewTicket } from "@/lib/types";

/** EXPERIMENTAL (2026-12-04): MedGemma 2 on the reviewer machine reads the
 *  finished report, its intake and the KKM passages it was built from, and
 *  lists disagreements. It never changes the report. Findings whose quote the
 *  backend could not find word for word are collapsed and greyed. */


const SEVERITY_STYLE: Record<string, string> = {
  critical: "bg-rose-600 text-white",
  major: "bg-amber-400 text-amber-950",
};

const POLL_MS = 4000;
const GIVE_UP_MS = 10 * 60_000;

/** Polls the review until it is finished (or 10 minutes have passed). */
export function useReview(ticket: ReviewTicket | null | undefined): ReviewResult | null {
  const key = ticket?.key ?? "";
  const [review, setReview] = useState<ReviewResult | null>(null);
  useEffect(() => {
    setReview(null);
    if (!key) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const started = Date.now();
    const tick = async () => {
      const r = await fetchReview(key);
      if (stopped) return;
      if (r) setReview(r);
      const finished = r && r.status !== "pending" && r.status !== "running";
      if (!finished && Date.now() - started < GIVE_UP_MS) timer = setTimeout(tick, POLL_MS);
    };
    tick();
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
    };
  }, [key]);
  return review;
}

function Finding({ f, muted }: { f: ReviewFinding; muted?: boolean }) {
  return (
    <li className={`rounded-md border px-3 py-2 text-sm ${
      muted
        ? "border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-700 dark:bg-slate-900/40 dark:text-slate-400"
        : "border-violet-200 bg-white text-slate-800 dark:border-violet-900 dark:bg-slate-900 dark:text-slate-100"
    }`}>
      <div className="flex flex-wrap items-center gap-2">
        <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
          muted ? "bg-slate-200 text-slate-600 dark:bg-slate-700 dark:text-slate-300" : SEVERITY_STYLE[f.severity]
        }`}>
          {f.severity}
        </span>
        <span className="text-xs font-semibold">{REVIEW_CATEGORY_LABEL[f.category] ?? f.category}</span>
        {f.origin === "dose_check" && (
          <span className="text-[10px] italic opacity-80">from the reviewer&apos;s dose comparison</span>
        )}
      </div>
      <p className="mt-1">{f.finding}</p>
      {f.report_text && (
        <p className="mt-1 text-xs">
          <span className="font-semibold">Report says:</span> “{f.report_text}”
        </p>
      )}
      {f.evidence_quote && (
        <p className="mt-1 text-xs">
          <span className="font-semibold">
            {evidenceLabel(f.evidence_id)}:
          </span>{" "}
          “{f.evidence_quote}”
        </p>
      )}
      {muted && f.reason && <p className="mt-1 text-[11px] italic">Not checked: {f.reason}.</p>}
    </li>
  );
}

export default function ReviewBox({
  ticket,
  review,
}: {
  ticket: ReviewTicket | null | undefined;
  review: ReviewResult | null;
}) {
  if (!ticket) return null;
  const status = review?.status ?? ticket.status;
  const label = review?.label ?? "Second-model review (MedGemma 2) — unverified";
  return (
    <section className="mx-5 my-4 rounded-lg border-2 border-violet-400 bg-violet-50 px-4 py-3 dark:border-violet-700 dark:bg-violet-950/40">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-xs font-bold uppercase tracking-wide text-violet-900 dark:text-violet-200">
          {label}
        </h3>
        <span className="rounded-full bg-violet-600 px-2 py-0.5 text-[10px] font-bold text-white">
          EXPERIMENTAL
        </span>
      </div>

      {(status === "pending" || status === "running") && (
        <p className="mt-2 text-sm text-violet-900 dark:text-violet-200">
          {status === "pending" ? "Queued for review…" : "MedGemma 2 is reading this report…"}{" "}
          <span className="text-xs opacity-80">Usually 1–2 minutes. The report above is complete and unaffected.</span>
        </p>
      )}

      {(status === "unavailable" || status === "error") && (
        <p className="mt-2 text-sm text-violet-900 dark:text-violet-200">
          Review {status === "unavailable" ? "unavailable" : "failed"}
          {review?.error ? `: ${review.error}` : ""}. The report above is complete and unaffected.
        </p>
      )}

      {status === "done" && review && (
        <>
          <p className="mt-2 text-[11px] leading-relaxed text-violet-900/80 dark:text-violet-200/80">
            {review.caveat}
          </p>
          {review.verified.length === 0 ? (
            <p className="mt-2 text-sm text-violet-900 dark:text-violet-200">
              No checked red-flag findings. This does not mean the report is correct.
            </p>
          ) : (
            <ul className="mt-2 space-y-2">
              {review.verified.map((f, i) => (
                <Finding key={`v-${i}`} f={f} />
              ))}
            </ul>
          )}
          {review.unverified.length > 0 && (
            <details className="mt-3">
              <summary className="cursor-pointer select-none text-xs text-slate-500 dark:text-slate-400">
                {review.unverified.length} point{review.unverified.length > 1 ? "s" : ""} without a
                verifiable source (model opinion, not checked)
              </summary>
              <ul className="mt-2 space-y-2">
                {review.unverified.map((f, i) => (
                  <Finding key={`u-${i}`} f={f} muted />
                ))}
              </ul>
            </details>
          )}
          {(review.drug_checks?.length ?? 0) > 0 && (
            <p className="mt-2 text-[11px] text-violet-900/80 dark:text-violet-200/80">
              Dose comparison: {review.drug_checks.length} drug
              {review.drug_checks.length > 1 ? "s" : ""} compared with the passages;{" "}
              {review.drug_checks.filter((c) => c.verdict === "differs").length} differ
              {review.drug_checks.filter((c) => c.verdict === "no_dose_in_passages").length > 0
                ? `, ${review.drug_checks.filter((c) => c.verdict === "no_dose_in_passages").length} with no dose in the passages sent`
                : ""}
              .
            </p>
          )}
          <p className="mt-2 text-[10px] text-slate-500 dark:text-slate-400">
            {review.model} · {review.elapsed_s != null ? `${review.elapsed_s.toFixed(0)} s` : ""} ·{" "}
            {review.passages_sent}/{review.passages_total} passages read
            {review.passages_full ? ` (${review.passages_full} in full)` : ""}
            {review.note ? ` · ${review.note}` : ""}
            {review.harness ? ` · harness ${review.harness}` : ""}
          </p>
        </>
      )}
    </section>
  );
}
