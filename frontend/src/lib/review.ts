/** Shared by the on-screen review box and the downloadable report. */
export const REVIEW_CATEGORY_LABEL: Record<string, string> = {
  dose_error: "Dose error",
  contraindicated: "Contraindicated for this patient",
  under_triage: "Under-triage",
  missed_danger_sign: "Danger sign not addressed",
  missed_critical_action: "Time-critical action missing",
  wrong_fact: "Wrong fact",
  internal_contradiction: "Report contradicts itself",
};

export const evidenceLabel = (id: string): string =>
  id === "INTAKE" ? "Intake" : id === "REPORT" ? "Report" : `[${id}]`;
