"use client";

import { useState } from "react";

import { flagReport } from "@/lib/api";
import { downloadTriageReport, printTriageReport } from "@/lib/report";
import ReviewBox, { useReview } from "@/components/ReviewBox";
import type { Contraindication, FlagReason, TriageColour, TriageResponse } from "@/lib/types";
import SourceList from "./SourceList";

const COLOUR_STYLES: Record<TriageColour, string> = {
  RED: "bg-red-600 text-white",
  YELLOW: "bg-amber-500 text-white",
  GREEN: "bg-emerald-700 text-white",
};

const DISPOSITION_LABEL: Record<string, string> = {
  RESUSCITATION_BAY: "Resuscitation bay",
  ADMIT_ICU_HDU: "Admit — ICU / HDU",
  ADMIT_WARD: "Admit — ward",
  ED_OBSERVATION: "ED observation",
  REFER_SPECIALIST: "Refer to specialist",
  DISCHARGE_WITH_FOLLOW_UP: "Discharge with follow-up",
};

const CONFIDENCE_STYLES: Record<string, string> = {
  HIGH: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
  MODERATE: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
  LOW: "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-300",
};

/** The model may emit source ids already bracketed ("[S1]") because the prompt
 *  template shows them that way — strip before re-bracketing. */
function Cite({ id }: { id: string }) {
  const clean = (id ?? "").trim().replace(/^\[|\]$/g, "");
  if (!clean) return null;
  return (
    <span className="ml-1 font-mono text-[10px] text-sky-700 dark:text-sky-400">
      [{clean}]
    </span>
  );
}

function Section({
  title,
  count,
  children,
}: {
  title: string;
  count?: number;
  children: React.ReactNode;
}) {
  return (
    <section className="border-t border-slate-100 px-5 py-4 dark:border-slate-800">
      <h3 className="mb-2 text-xs font-semibold tracking-wide text-slate-500 uppercase">
        {title}
        {count != null && <span className="ml-1 text-slate-400">({count})</span>}
      </h3>
      {children}
    </section>
  );
}

const EMPTY = (
  <p className="text-sm text-slate-500 italic">
    None identified from the retrieved sources.
  </p>
);

export default function DiagnosticCard({ result }: { result: TriageResponse }) {
  const review = useReview(result.review);
  const d = result.diagnostic;

  return (
    <div className="space-y-4">
      {result.corpus_warnings.length > 0 && (
        <div className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 dark:border-amber-800 dark:bg-amber-950/40">
          <p className="mb-1 text-xs font-semibold text-amber-900 dark:text-amber-300">
            Corpus caveats — read before acting
          </p>
          <ul className="list-disc space-y-0.5 pl-4 text-xs text-amber-900 dark:text-amber-300/90">
            {result.corpus_warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        {/* MTS 2022 badge */}
        <div className="flex flex-wrap items-center gap-4 px-5 py-4">
          <div
            className={`flex flex-col items-center rounded-xl px-5 py-3 ${COLOUR_STYLES[result.triage_colour]}`}
          >
            <span className="text-[10px] font-semibold tracking-widest uppercase opacity-90">
              MTS 2022
            </span>
            <span className="text-3xl leading-none font-bold">
              {d.mts_triage_level}
            </span>
            <span className="mt-0.5 text-[11px] font-semibold tracking-wide">
              {d.mts_triage_label.replace("_", " ")}
            </span>
          </div>
          <div className="min-w-48 flex-1">
            <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Time to treatment: {d.time_to_treatment}
            </p>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
              {d.triage_rationale}
            </p>
            {d.triage_provisional_note ? (
              <p className="mt-2 rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
                {d.triage_provisional_note}
              </p>
            ) : null}
            {d.reassessment ? (
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                {d.reassessment}
              </p>
            ) : null}
          </div>
          <div className="flex flex-col items-end gap-2">
            <div className="text-right text-[11px] text-slate-400">
              <p>{result.model}</p>
              <p>{(result.latency_ms / 1000).toFixed(1)}s</p>
              {result.provenance?.audit_id ? (
                <p className="font-mono" title="Audit record of this report">
                  {result.provenance.audit_id}
                </p>
              ) : null}
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => downloadTriageReport(result, review)}
                title="Save a self-contained, printable HTML report of these findings"
                className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-slate-900 dark:bg-slate-700 dark:hover:bg-slate-600"
              >
                Download report
              </button>
              <button
                type="button"
                onClick={() => printTriageReport(result, review)}
                title="Open the print dialog — choose a printer, or Save as PDF"
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              >
                Print / PDF
              </button>
              {result.provenance?.audit_id ? (
                <FlagButton reportId={result.provenance.audit_id} />
              ) : null}
            </div>
          </div>
        </div>

        {/* Safety checks sit ABOVE everything clinical. An absolute
            contraindication that a reader has to scroll to is not a safeguard.
            Grouped by flagged recommendation: one GTN order objected to on
            three grounds is ONE problem with three reasons, not six alerts. */}
        {(d.contraindications?.length ?? 0) > 0 &&
          (() => {
            const groups = new Map<string, Contraindication[]>();
            for (const c of d.contraindications!) {
              const key = `${c.item}||${c.where}`;
              groups.set(key, [...(groups.get(key) ?? []), c]);
            }
            const worst = (g: Contraindication[]) =>
              g.some((c) => c.severity === "ABSOLUTE") ? "ABSOLUTE" : "CAUTION";
            const ordered = [...groups.values()].sort((a, b) =>
              worst(a) === worst(b) ? 0 : worst(a) === "ABSOLUTE" ? -1 : 1,
            );
            const nAbs = ordered.filter((g) => worst(g) === "ABSOLUTE").length;
            return (
              <div className="mx-5 mb-4 rounded-lg border-2 border-rose-500 bg-rose-50 px-4 py-3 dark:border-rose-700 dark:bg-rose-950/50">
                <p className="text-xs font-bold uppercase tracking-wide text-rose-900 dark:text-rose-200">
                  Automated safety checks
                </p>
                {nAbs > 0 && (
                  <p className="mt-1 text-sm font-semibold text-rose-900 dark:text-rose-100">
                    {nAbs} recommendation{nAbs > 1 ? "s" : ""} the model proposed{" "}
                    {nAbs > 1 ? "are" : "is"} absolutely contraindicated for this
                    patient and {nAbs > 1 ? "were" : "was"} removed from the plan.
                  </p>
                )}
                <ul className="mt-2 space-y-2">
                  {ordered.map((g, i) => {
                    const sev = worst(g);
                    return (
                      <li
                        key={`${g[0].item}-${i}`}
                        className="text-sm text-rose-900 dark:text-rose-100"
                      >
                        <span
                          className={`mr-2 inline-block rounded-full px-2 py-0.5 text-[10px] font-bold ${
                            sev === "ABSOLUTE"
                              ? "bg-rose-600 text-white"
                              : "bg-amber-400 text-amber-950"
                          }`}
                        >
                          {sev}
                          {g.length > 1 ? ` ×${g.length}` : ""}
                        </span>
                        <strong>{g[0].item}</strong>{" "}
                        <span className="text-rose-700 dark:text-rose-300">
                          ({g[0].where})
                        </span>
                        <ul className="mt-1 space-y-1">
                          {g.map((c, j) => (
                            <li
                              key={j}
                              className="text-xs text-rose-800 dark:text-rose-200/90"
                            >
                              <em>&ldquo;{c.trigger}&rdquo;</em> — {c.reason}
                            </li>
                          ))}
                        </ul>
                      </li>
                    );
                  })}
                </ul>
              </div>
            );
          })()}

        {(d.completeness_gaps?.length ?? 0) > 0 && (
          <div className="mx-5 mb-4 rounded-lg border border-orange-300 bg-orange-50 px-4 py-3 dark:border-orange-800 dark:bg-orange-950/40">
            <p className="text-xs font-semibold text-orange-900 dark:text-orange-300">
              Not addressed in this report
            </p>
            <p className="mt-1 text-sm text-orange-900 dark:text-orange-200">
              {d.completeness_gaps!.map((g) => g.element).join(" · ")}
            </p>
            {d.completeness_gaps!
              .filter((g) => g.quote)
              .map((g, i) => (
                <p key={i} className="mt-1 text-xs text-orange-900 dark:text-orange-200">
                  <span className="font-semibold">{g.element} — the guideline says: </span>
                  &ldquo;{g.quote}&rdquo;{" "}
                  <span className="opacity-80">[{g.quote_source}]</span>
                </p>
              ))}
            <p className="mt-1 text-xs text-orange-800/80 dark:text-orange-300/80">
              Read {d.completeness_gaps![0].guideline} before acting.
            </p>
          </div>
        )}

        {(d.knowledge_gaps?.length ?? 0) > 0 && (
          <div className="mx-5 mb-4 rounded-lg border border-violet-300 bg-violet-50 px-4 py-3 dark:border-violet-800 dark:bg-violet-950/40">
            <p className="text-xs font-semibold text-violet-900 dark:text-violet-300">
              Not covered by KKM sources
            </p>
            {d.knowledge_gaps!.map((g, i) => (
              <p key={i} className="mt-1 text-sm text-violet-900 dark:text-violet-200">
                {g.statement}
              </p>
            ))}
            {(() => {
              const links = d.knowledge_gaps!.flatMap((g) => g.references ?? [])
                .filter((r, i, all) => all.findIndex((x) => x.url === r.url) === i);
              return links.length > 0 ? (
                <ul className="mt-1 list-disc pl-5 text-xs text-violet-900 dark:text-violet-200">
                  {links.map((r, i) => (
                    <li key={i}>
                      <a href={r.url} target="_blank" rel="noopener noreferrer" className="underline">
                        {r.title}
                      </a>
                      {r.reason ? <span className="opacity-80"> — {r.reason}</span> : null}
                    </li>
                  ))}
                </ul>
              ) : null;
            })()}
          </div>
        )}

        {(d.consistency_warning ||
          d.dose_completeness_warning ||
          d.avoid_warning ||
          d.differential_warning ||
          d.second_pass_note ||
          d.complication_note ||
          d.citation_alignment_note ||
          d.drug_indication_warning ||
          d.citation_warning ||
          d.urgency_warning ||
          d.redirection_warning ||
          d.parse_warning) && (
          <div className="mx-5 mb-4 rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 dark:border-amber-800 dark:bg-amber-950/40">
            <p className="text-xs font-semibold text-amber-900 dark:text-amber-300">
              Grounding checks
            </p>
            {[
              d.parse_warning,
              d.consistency_warning,
              d.avoid_warning,
              d.differential_warning,
              d.second_pass_note,
              d.complication_note,
              d.citation_alignment_note,
              d.dose_completeness_warning,
              d.drug_indication_warning,
              d.urgency_warning,
              d.redirection_warning,
              d.citation_warning,
            ]
              .filter(Boolean)
              .map((w, i) => (
                <p key={i} className="mt-1 text-sm text-amber-900 dark:text-amber-200">
                  {w}
                </p>
              ))}
          </div>
        )}

        {d.prescriber_category_warning && (
          <div className="mx-5 mb-4 rounded-lg border border-rose-300 bg-rose-50 px-4 py-3 dark:border-rose-800 dark:bg-rose-950/40">
            <p className="text-xs font-semibold text-rose-900 dark:text-rose-300">
              Prescriber-category warning
            </p>
            <p className="mt-1 text-sm text-rose-900 dark:text-rose-200">
              {d.prescriber_category_warning}
            </p>
          </div>
        )}

        {(d.source_cautions?.length ?? 0) > 0 && (
          <Section title="Cautions from the guidelines" count={d.source_cautions!.length}>
            <ul className="space-y-2">
              {d.source_cautions!.map((c, i) => (
                <li
                  key={`${i}-${c.label}`}
                  className="rounded-lg border-l-4 border-amber-500 bg-amber-50/60 px-3 py-2 dark:bg-amber-950/30"
                >
                  <p className="text-sm font-medium text-slate-900 dark:text-slate-100">
                    {c.label}
                    <Cite id={c.source_id} />
                    {c.external && (
                      <span className="ml-2 rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-700 dark:bg-slate-700 dark:text-slate-200">
                        non-KKM source
                      </span>
                    )}
                  </p>
                  <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-400">&ldquo;{c.quote}&rdquo;</p>
                </li>
              ))}
            </ul>
          </Section>
        )}

        <Section title="Red flags" count={d.red_flags.length}>
          {d.red_flags.length === 0 ? (
            EMPTY
          ) : (
            <ul className="space-y-2">
              {d.red_flags.map((flag, i) => (
                <li
                  key={`${i}-${flag.flag}`}
                  className="rounded-lg border-l-4 border-rose-500 bg-rose-50/60 px-3 py-2 dark:bg-rose-950/30"
                >
                  <p className="text-sm font-medium text-slate-900 dark:text-slate-100">
                    {flag.flag}
                    <Cite id={flag.source_id} />
                    {flag.origin === "source" && (
                      <span className="ml-2 rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-700 dark:bg-slate-700 dark:text-slate-200">
                        added from source
                      </span>
                    )}
                  </p>
                  <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-400">
                    {flag.why_it_matters}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </Section>

        <Section title="Primary diagnosis">
          <div className="flex flex-wrap items-center gap-2">
            <p className="text-base font-semibold text-slate-900 dark:text-slate-100">
              {d.primary_diagnosis.condition}
            </p>
            <span
              className={`rounded px-2 py-0.5 text-[10px] font-semibold ${CONFIDENCE_STYLES[d.primary_diagnosis.confidence]}`}
            >
              {d.primary_diagnosis.confidence} CONFIDENCE
            </span>
          </div>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            {d.primary_diagnosis.reasoning}
          </p>
          {d.primary_diagnosis.supporting_cpg && (
            <p className="mt-1 text-xs text-slate-500">
              Governing guideline: {d.primary_diagnosis.supporting_cpg}
            </p>
          )}
          {d.differential_diagnoses.length > 0 && (
            <div className="mt-3">
              <p className="mb-1 text-xs font-medium text-slate-500">
                Differentials to exclude
              </p>
              <ul className="space-y-1">
                {d.differential_diagnoses.map((diff, i) => (
                  <li key={`${i}-${diff.condition}`} className="text-xs text-slate-600 dark:text-slate-400">
                    <span className="font-medium text-slate-800 dark:text-slate-200">
                      {diff.condition}
                    </span>{" "}
                    — {diff.discriminating_feature}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </Section>

        <Section title="Immediate actions" count={d.immediate_actions.length}>
          {d.immediate_actions.length === 0 ? (
            EMPTY
          ) : (
            <ol className="space-y-2">
              {[...d.immediate_actions]
                .sort((a, b) => a.sequence - b.sequence)
                .map((action, i) => (
                  <li key={`${i}-${action.sequence}`} className="flex gap-3">
                    <span className="mt-0.5 flex size-5 shrink-0 items-center justify-center rounded-full bg-sky-600 text-[11px] font-semibold text-white">
                      {action.sequence}
                    </span>
                    <div>
                      <p className="text-sm text-slate-800 dark:text-slate-200">
                        {action.action}
                        <Cite id={action.source_id} />
                        {action.origin === "source" && (
                        <span className="ml-2 rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-700 dark:bg-slate-700 dark:text-slate-200">
                          added from source
                        </span>
                      )}
                      </p>
                      <p className="text-xs font-medium text-sky-700 dark:text-sky-400">
                        {action.timeframe}
                      </p>
                      {action.source_quote && (
                        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                          &ldquo;{action.source_quote}&rdquo;{" "}
                          <span className="opacity-80">[{action.source_where}]</span>
                        </p>
                      )}
                    </div>
                  </li>
                ))}
            </ol>
          )}
        </Section>

        {d.investigations.length > 0 && (
          <Section title="Investigations" count={d.investigations.length}>
            <div className="w-full overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="bg-slate-50 dark:bg-slate-800">
                  <tr>
                    <th className="px-3 py-2 font-semibold">Test</th>
                    <th className="px-3 py-2 font-semibold">Urgency</th>
                    <th className="px-3 py-2 font-semibold">Rationale</th>
                  </tr>
                </thead>
                <tbody>
                  {d.investigations.map((investigation, i) => (
                    <tr
                      key={`${i}-${investigation.test}`}
                      className="border-t border-slate-100 dark:border-slate-800"
                    >
                      <td className="px-3 py-2 font-medium text-slate-800 dark:text-slate-200">
                        {investigation.test}
                        {investigation.source_id && <Cite id={investigation.source_id} />}
                        {investigation.origin === "source" && (
                        <span className="ml-2 rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-700 dark:bg-slate-700 dark:text-slate-200">
                          added from source
                        </span>
                      )}
                      {investigation.source_quote && (
                        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                          &ldquo;{investigation.source_quote}&rdquo;{" "}
                          <span className="opacity-80">[{investigation.source_where}]</span>
                        </p>
                      )}
                      </td>
                      <td className="px-3 py-2 whitespace-nowrap text-sky-700 dark:text-sky-400">
                        {investigation.urgency}
                      </td>
                      <td className="px-3 py-2 text-slate-600 dark:text-slate-400">
                        {investigation.rationale}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Section>
        )}

        {/* Drug dosing card */}
        <Section title="KKM drug dosing" count={d.drug_recommendations.length}>
          {d.drug_recommendations.length === 0 ? (
            EMPTY
          ) : (
            <ul className="grid gap-3 lg:grid-cols-2">
              {d.drug_recommendations.map((drug, i) => {
                const unverified =
                  drug.prescriber_category === "NOT_IN_RETRIEVED_SOURCES";
                return (
                  <li
                    key={`${i}-${drug.drug_name}`}
                    className="rounded-lg border border-slate-200 p-3 dark:border-slate-800"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                        {drug.drug_name}
                      </p>
                      <span
                        className={`rounded px-2 py-0.5 font-mono text-[10px] font-semibold ${
                          unverified
                            ? "bg-slate-200 text-slate-600 dark:bg-slate-800 dark:text-slate-400"
                            : "bg-indigo-100 text-indigo-800 dark:bg-indigo-950 dark:text-indigo-300"
                        }`}
                        title={drug.prescriber_category_meaning}
                      >
                        {unverified ? "NOT IN FORMULARY" : `CAT. ${drug.prescriber_category}`}
                      </span>
                      <Cite id={drug.source_id} />
                    </div>
                    <p className="mt-1 text-xs text-slate-500">{drug.indication}</p>
                    <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-xs">
                      {[
                        [
                          "Adult dose",
                          drug.route_doses?.length
                            ? "By treatment route, listed below"
                            : drug.adult_dose,
                        ],
                        ["Paediatric dose", drug.paediatric_dose],
                        ["Route", drug.route],
                        ["Frequency", drug.frequency],
                        ["Duration", drug.duration],
                      ]
                        .filter(([, value]) => value)
                        .map(([label, value]) => (
                          <div key={label}>
                            <dt className="text-slate-400">{label}</dt>
                            <dd className="font-medium text-slate-800 dark:text-slate-200">
                              {value}
                            </dd>
                          </div>
                        ))}
                    </dl>
                    {drug.cautions && (
                      <p className="mt-2 border-t border-slate-100 pt-2 text-xs text-amber-800 dark:border-slate-800 dark:text-amber-400">
                        {drug.cautions}
                      </p>
                    )}
                    {/* The authoritative dose, quoted verbatim. The figure in
                        the table above is the model's; these lines come from the
                        formulary and the guideline. */}
                    {(drug.dose_source_fukkm ||
                      drug.dose_source_cpg ||
                      drug.dose_verdict) && (
                      <div className="mt-2 rounded border-l-2 border-slate-300 bg-slate-50 px-2.5 py-2 dark:border-slate-600 dark:bg-slate-800/50">
                        {drug.dose_verdict && (
                          <span
                            className={`inline-block rounded px-1.5 py-0.5 text-[10px] font-bold ${
                              drug.dose_verdict === "VERIFIED" && drug.dose_source_cpg
                                ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300"
                                : drug.dose_verdict === "EXCEEDS_MAXIMUM" ||
                                    drug.dose_verdict === "EXCEEDS_GUIDELINE_DOSE" ||
                                    drug.dose_verdict === "BELOW_CONDITION_DOSE"
                                  ? "bg-rose-600 text-white"
                                  : drug.dose_verdict === "DIFFERS_FROM_SOURCE" ||
                                      drug.dose_verdict === "SOURCES_DISAGREE" ||
                                      drug.dose_verdict === "ROUTE_DEPENDENT"
                                    ? "bg-amber-300 text-amber-950"
                                    : "bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-300"
                            }`}
                          >
                            {drug.dose_verdict === "VERIFIED"
                              ? drug.dose_source_cpg
                                ? "DOSE VERIFIED"
                                : "MATCHES FORMULARY ONLY"
                              : drug.dose_verdict === "EXCEEDS_MAXIMUM"
                                ? "EXCEEDS STATED MAXIMUM"
                                : drug.dose_verdict === "EXCEEDS_GUIDELINE_DOSE"
                                ? "ABOVE GUIDELINE DOSE"
                                : drug.dose_verdict === "BELOW_CONDITION_DOSE"
                                ? "BELOW THIS CONDITION'S DOSE"
                                : drug.dose_verdict === "SOURCES_DISAGREE"
                                ? "KKM SOURCES DISAGREE"
                                : drug.dose_verdict === "ROUTE_DEPENDENT"
                                ? "CHOOSE BY TREATMENT ROUTE"
                                : drug.dose_verdict === "DIFFERS_FROM_SOURCE"
                                  ? "DIFFERS FROM SOURCE"
                                  : "DOSE NOT VERIFIED"}
                          </span>
                        )}
                        {drug.dose_corrected_from && (
                          <p className="mt-1 text-[11px] text-amber-800 dark:text-amber-400">
                            <span className="mr-1 inline-block rounded bg-amber-300 px-1.5 py-0.5 text-[10px] font-bold text-amber-950">
                              DOSE CORRECTED BY THE APP
                            </span>
                            The model wrote: {drug.dose_corrected_from}
                          </p>
                        )}
                        {drug.route_doses?.map((row) => (
                          <div
                            key={row.route}
                            className="mt-1.5 text-[11px] text-slate-700 dark:text-slate-200"
                          >
                            <p>
                              <span className="font-semibold">{row.route}: </span>
                              {row.dose}
                            </p>
                            <p className="text-slate-500 dark:text-slate-400">
                              &ldquo;{row.quote}&rdquo; [{row.where}]
                              {row.note ? ` ${row.note}` : ""}
                            </p>
                          </div>
                        ))}
                        {drug.dose_source_fukkm && (
                          <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-300">
                            <span className="font-semibold text-slate-500">Formulary: </span>
                            {drug.dose_source_fukkm}
                          </p>
                        )}
                        {drug.dose_source_cpg && (
                          <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-300">
                            <span className="font-semibold text-slate-500">Guideline: </span>
                            {drug.dose_source_cpg}
                          </p>
                        )}
                        {drug.dose_for_patient && (
                          <p className="mt-1 text-[11px] font-semibold text-emerald-800 dark:text-emerald-300">
                            <span className="text-slate-500 dark:text-slate-400">Source dose for this patient: </span>
                            {drug.dose_for_patient}
                          </p>
                        )}
                        {drug.dose_verdict !== "VERIFIED" &&
                          drug.dose_verdict_detail && (
                            <p className="mt-1 text-[11px] text-amber-800 dark:text-amber-400">
                              <span className="font-semibold">Check: </span>
                              {drug.dose_verdict_detail}
                            </p>
                          )}
                      </div>
                    )}
                    {drug.indication_status && (
                      <p
                        className={`mt-1 text-[11px] ${
                          drug.indication_status === "CONDITIONAL"
                            ? "text-amber-800 dark:text-amber-400"
                            : "text-slate-500 dark:text-slate-400"
                        }`}
                        title={drug.indication_basis}
                      >
                        <span className="font-semibold">
                          {drug.indication_status === "SUPPORTED"
                            ? "Indication supported"
                            : drug.indication_status === "SYMPTOMATIC"
                              ? "For a symptom this patient has"
                              : "Only if the differential it treats is confirmed"}
                          :{" "}
                        </span>
                        {drug.indication_basis}
                      </p>
                    )}
                    <p className="mt-1 text-[11px] text-slate-400">
                      {drug.prescriber_category_meaning}
                    </p>
                  </li>
                );
              })}
            </ul>
          )}
        </Section>

        <Section title="Disposition">
          <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            {DISPOSITION_LABEL[d.disposition] ?? d.disposition}
            {d.referral_required && d.referral_to && (
              <span className="ml-2 font-normal text-slate-600 dark:text-slate-400">
                → {d.referral_to}
              </span>
            )}
          </p>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            {d.disposition_justification}
          </p>
        </Section>

        {d.vitals_interpretation.length > 0 && (
          <Section title="Vital-sign interpretation" count={d.vitals_interpretation.length}>
            <ul className="space-y-1">
              {d.vitals_interpretation.map((vital) => (
                <li key={vital.parameter} className="text-xs">
                  <span className="font-medium text-slate-800 dark:text-slate-200">
                    {vital.parameter}: {vital.value}
                  </span>
                  <span className="text-slate-600 dark:text-slate-400">
                    {" "}
                    — {vital.interpretation}
                  </span>
                  {vital.mts_level_triggered && (
                    <span className="ml-1 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-600 dark:bg-slate-800 dark:text-slate-400">
                      triggers {vital.mts_level_triggered}
                    </span>
                  )}
                </li>
              ))}
            </ul>
          </Section>
        )}

        {d.evidence_gaps && (
          <Section title="Evidence gaps">
            <p className="text-sm text-slate-600 dark:text-slate-400">
              {d.evidence_gaps}
            </p>
          </Section>
        )}

        {/* EXPERIMENTAL second-model review: a separate box, after the KKM
            content, never mixed into it. Absent unless REVIEWER_ENABLED=1. */}
        <ReviewBox ticket={result.review} review={review} />

        <div className="border-t border-slate-100 bg-slate-50 px-5 py-3 dark:border-slate-800 dark:bg-slate-950/50">
          <p className="text-[11px] leading-relaxed text-slate-500">
            {result.disclaimer}
          </p>
        </div>
      </div>

      {(d.external_references?.length ?? 0) > 0 && (
          <div className="mx-5 mb-4 rounded-lg border border-sky-200 bg-sky-50 px-4 py-3 dark:border-sky-900 dark:bg-sky-950/40">
            <p className="text-xs font-semibold text-sky-900 dark:text-sky-300">
              References to consult — not used to generate this report
            </p>
            <ul className="mt-1 list-disc pl-5 text-sm text-sky-900 dark:text-sky-200">
              {d.external_references!.map((r, i) => (
                <li key={i}>
                  <a href={r.url} target="_blank" rel="noopener noreferrer" className="underline">
                    {r.title}
                  </a>{" "}
                  <span className="text-xs opacity-80">— {r.reason}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
        {(result.retrieval_notes?.length ?? 0) > 0 && (
          <details className="mx-5 mb-3 text-xs text-slate-500 dark:text-slate-400">
            <summary className="cursor-pointer select-none">How the sources were chosen</summary>
            <ul className="mt-1 list-disc pl-5">
              {result.retrieval_notes!.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          </details>
        )}
        <SourceList sources={result.sources} />
    </div>
  );
}

const FLAG_REASONS: Array<[FlagReason, string]> = [
  ["wrong_triage", "Triage level is wrong"],
  ["wrong_diagnosis", "Diagnosis is wrong"],
  ["wrong_drug", "A drug or dose is wrong"],
  ["missing_item", "Something important is missing"],
  ["wrong_source", "A citation does not support its claim"],
  ["other", "Other"],
];

/** One-click objection, recorded against this report's audit row. Every
 *  clinician who uses the tool becomes a reviewer of it. */
function FlagButton({ reportId }: { reportId: string }) {
  const [open, setOpen] = useState(false);
  const [reason, setReason] = useState<FlagReason>("wrong_triage");
  const [note, setNote] = useState("");
  const [state, setState] = useState<"idle" | "saving" | "saved" | "error">("idle");

  async function save() {
    setState("saving");
    try {
      await flagReport(reportId, reason, note);
      setState("saved");
      setOpen(false);
    } catch {
      setState("error");
    }
  }

  if (state === "saved") {
    return <span className="text-xs text-emerald-700 dark:text-emerald-400">Flag recorded</span>;
  }
  return (
    <span className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        title="Record an objection to this report"
        className="rounded-lg border border-rose-300 px-3 py-1.5 text-xs font-medium text-rose-700 transition hover:bg-rose-50 dark:border-rose-800 dark:text-rose-300 dark:hover:bg-rose-950/40"
      >
        Flag this report
      </button>
      {open && (
        <span className="absolute right-0 z-10 mt-2 flex w-72 flex-col gap-2 rounded-lg border border-slate-200 bg-white p-3 text-left shadow-lg dark:border-slate-700 dark:bg-slate-900">
          <select
            value={reason}
            onChange={(e) => setReason(e.target.value as FlagReason)}
            className="rounded border border-slate-300 bg-transparent px-2 py-1 text-xs dark:border-slate-700"
          >
            {FLAG_REASONS.map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
          <textarea
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder="What is wrong? (optional)"
            rows={3}
            className="rounded border border-slate-300 bg-transparent px-2 py-1 text-xs dark:border-slate-700"
          />
          <button
            type="button"
            onClick={save}
            disabled={state === "saving"}
            className="rounded bg-rose-600 px-3 py-1 text-xs font-medium text-white hover:bg-rose-700 disabled:opacity-50"
          >
            {state === "saving" ? "Saving…" : "Record flag"}
          </button>
          {state === "error" && (
            <span className="text-xs text-rose-700">Could not record the flag - is the API running?</span>
          )}
        </span>
      )}
    </span>
  );
}
