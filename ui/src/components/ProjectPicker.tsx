import type { ProjectSummary } from "../types";
import { SegmentedControl } from "../vendor/affectui/segmented-control-clean";
import { Select } from "../vendor/affectui/select-clean";
import { fmtInt } from "../lib/format";

/** Chips for a handful of projects; a Select once there are more than fit on one line. */
export function ProjectPicker({
  projects,
  value,
  onChange,
  allLabel,
  ariaLabel,
}: {
  projects: ProjectSummary[];
  value: string;
  onChange: (value: string) => void;
  allLabel: string;
  ariaLabel: string;
}) {
  if (projects.length <= 5) {
    return (
      <SegmentedControl
        aria-label={ariaLabel}
        size="sm"
        value={value}
        onChange={onChange}
        className="project-seg"
        options={[{ value: "all", label: allLabel }, ...projects.map((p) => ({ value: p.id, label: p.name }))]}
      />
    );
  }
  const sorted = [...projects].sort((a, b) => b.memories - a.memories || a.name.localeCompare(b.name));
  return (
    <Select
      size="sm"
      aria-label={ariaLabel}
      className="project-select"
      value={value}
      onChange={(v) => onChange(v)}
      options={[
        { value: "all", label: allLabel, description: `${fmtInt(projects.length)} projects` },
        ...sorted.map((p) => ({ value: p.id, label: p.name, description: `${fmtInt(p.memories)} memories` })),
      ]}
    />
  );
}
