import { useEffect, useMemo, useState } from "react";
import type { Campaign, CampaignInput, TrackedPrompt } from "../types";
import { api, ApiError } from "../api";
import { bumpData, useLoad } from "../lib/hooks";
import { useConfig } from "../lib/config";
import { useWords } from "../lib/words";
import { fmtAgo, fmtDate, fmtInt } from "../lib/format";
import { navigate, useRoute } from "../lib/router";
import { PageHeader, ErrorNote } from "../components/PageHeader";
import { TruthShape } from "../components/Chips";
import { useToast } from "../components/Toasts";
import { Card, CardHeader } from "../vendor/affectui/card-clean";
import { Badge } from "../vendor/affectui/badge-clean";
import { Button } from "../vendor/affectui/button-clean";
import { Dialog, AlertDialog } from "../vendor/affectui/dialog-clean";
import { TextField } from "../vendor/affectui/text-field-clean";
import { TextArea } from "../vendor/affectui/text-area-clean";
import { Checkbox } from "../vendor/affectui/checkbox-clean";
import { SegmentedControl } from "../vendor/affectui/segmented-control-clean";
import { EmptyState } from "../vendor/affectui/empty-state-clean";
import { Loading, Skeleton } from "../vendor/affectui/skeleton-clean";
import { IconCampaign, IconExternal, IconHistory, IconMap, IconPencil, IconPlus, IconTrash } from "../icons";

// Limits from docs/aeo-embed.md
const MAX_MESSAGES = 12;
const MAX_PROMPTS = 50;
const MAX_STATEMENT = 600;
const MAX_SUBJECT = 120;

const STATUS_TONE: Record<string, "success" | "warning" | "neutral"> = { active: "success", paused: "warning", draft: "neutral" };
const STATUS_LABEL: Record<string, string> = { active: "Active", paused: "Paused", draft: "Draft" };

export function CampaignsScreen() {
  const config = useConfig();
  const w = useWords();
  const route = useRoute();
  const [nonce, setNonce] = useState(0);
  const list = useLoad((s) => api.campaigns(s), `campaigns:${nonce}`);
  const [selected, setSelected] = useState<string | null>(null);
  const [editing, setEditing] = useState<Campaign | "new" | null>(route.params.get("new") === "1" && config.canEdit ? "new" : null);
  const reload = () => setNonce((n) => n + 1);

  const campaigns = list.data?.campaigns ?? [];
  const current = campaigns.find((c) => c.id === selected) ?? campaigns[0] ?? null;

  return (
    <div className="page page--campaigns">
      <PageHeader
        title="Campaigns"
        description={`The facts you want AI engines to state about ${w.brand}. Memoripy checks every answer against them and marks each claim current, outdated or wrong.`}
        actions={
          config.canEdit && (
            <Button icon={<IconPlus />} onClick={() => setEditing("new")}>
              New campaign
            </Button>
          )
        }
      />

      {list.error && !list.data ? (
        <ErrorNote error={list.error} onRetry={list.reload} />
      ) : !list.data ? (
        <Loading label="Loading campaigns" className="campaigns">
          <div className="campaigns__list">
            {[0, 1, 2].map((i) => (
              <Skeleton key={i} height={96} radius={12} />
            ))}
          </div>
          <Skeleton height={420} radius={12} />
        </Loading>
      ) : campaigns.length === 0 ? (
        <EmptyState
          icon={<IconCampaign />}
          title="No campaigns yet"
          text="Create a campaign with the facts you want engines to state, like a new price or a launch."
          action={
            config.canEdit && (
              <Button variant="secondary" size="sm" icon={<IconPlus />} onClick={() => setEditing("new")}>
                New campaign
              </Button>
            )
          }
        />
      ) : (
        <div className="campaigns">
          <ul className="campaigns__list" aria-label="Campaigns">
            {campaigns.map((c) => (
              <Card key={c.id} as="li" interactive selected={current?.id === c.id}>
                <CardHeader
                  titleAs="p"
                  icon={<IconCampaign />}
                  title={
                    <button type="button" aria-pressed={current?.id === c.id} onClick={() => setSelected(c.id)}>
                      {c.name}
                    </button>
                  }
                  description={c.goal || undefined}
                  action={<Badge tone={STATUS_TONE[c.status] ?? "neutral"}>{STATUS_LABEL[c.status] ?? c.status}</Badge>}
                />
                <p className="campaigns__meta">
                  {c.messages.length} {c.messages.length === 1 ? "fact" : "facts"} · {c.promptIds.length} {c.promptIds.length === 1 ? "prompt" : "prompts"}
                  {c.updatedAt ? ` · updated ${fmtAgo(c.updatedAt)}` : ""}
                </p>
              </Card>
            ))}
          </ul>
          {current && (
            <CampaignDetail
              key={current.id}
              campaign={current}
              prompts={list.data.prompts}
              canEdit={config.canEdit}
              onEdit={() => setEditing(current)}
              onDeleted={() => {
                setSelected(null);
                reload();
              }}
            />
          )}
        </div>
      )}

      {editing && list.data && (
        <CampaignEditor
          key={editing === "new" ? "new" : `${editing.id}:${editing.revision}`}
          campaign={editing === "new" ? null : editing}
          prompts={list.data.prompts}
          onClose={() => {
            setEditing(null);
            if (route.params.get("new")) navigate("campaigns", {}, true);
          }}
          onSaved={(c) => {
            setEditing(null);
            setSelected(c.id);
            reload();
            bumpData();
          }}
          onStale={() => {
            setEditing(null);
            reload();
          }}
        />
      )}
    </div>
  );
}

/* ---------------------------------------------------------------- detail */

function CampaignDetail({
  campaign: c,
  prompts,
  canEdit,
  onEdit,
  onDeleted,
}: {
  campaign: Campaign;
  prompts: TrackedPrompt[];
  canEdit: boolean;
  onEdit: () => void;
  onDeleted: () => void;
}) {
  const toast = useToast();
  const promptById = useMemo(() => new Map(prompts.map((p) => [p.id, p])), [prompts]);
  const tracked = c.promptIds.map((id) => promptById.get(id)).filter((p): p is TrackedPrompt => !!p);

  const remove = async () => {
    try {
      await api.deleteCampaign(c.id);
      toast(`Deleted “${c.name}”.`);
      bumpData();
      onDeleted();
    } catch (e) {
      toast((e as Error).message, "error");
      throw e;
    }
  };

  return (
    <section className="campaign" aria-labelledby="campaign-h">
      <header className="campaign__head">
        <div className="campaign__titles">
          <div className="campaign__chips">
            <Badge tone={STATUS_TONE[c.status] ?? "neutral"} dot={c.status === "active"}>
              {STATUS_LABEL[c.status] ?? c.status}
            </Badge>
            {c.launchedOn && <span className="muted">Launched {fmtDate(c.launchedOn)}</span>}
            <span className="muted">Revision {c.revision}</span>
          </div>
          <h2 id="campaign-h" className="campaign__name">
            {c.name}
          </h2>
          {c.goal && <p className="campaign__goal">{c.goal}</p>}
        </div>
        <div className="campaign__actions">
          <Button variant="secondary" size="sm" icon={<IconMap />} onClick={() => navigate("map", { project: c.id })}>
            On the map
          </Button>
          {canEdit && (
            <>
              <Button variant="secondary" size="sm" icon={<IconPencil />} onClick={onEdit}>
                Edit
              </Button>
              <AlertDialog
                trigger={
                  <Button variant="destructive" size="sm" icon={<IconTrash />}>
                    Delete
                  </Button>
                }
                title={`Delete “${c.name}”?`}
                description="Engines' claims stop being checked against its facts. Claims already read stay in memory with their history."
                confirmLabel="Delete campaign"
                cancelLabel="Keep it"
                danger
                onConfirm={remove}
              />
            </>
          )}
        </div>
      </header>

      <h3 className="campaign__h">Facts engines should state</h3>
      {c.messages.length === 0 ? (
        <p className="muted">No facts yet.</p>
      ) : (
        <ol className="messages">
          {c.messages.map((m) => (
            <li key={m.id} className="message">
              <p className="message__subject">
                <TruthShape size={11} /> {m.subject}
              </p>
              <p className="message__statement">{m.statement}</p>
              <p className="message__meta">
                {m.validFrom ? `True since ${fmtDate(m.validFrom)}` : "True now"}
                {m.url && (
                  <>
                    {" · "}
                    <a href={m.url} target="_blank" rel="noopener noreferrer" className="message__url">
                      {m.url.replace(/^https?:\/\//, "")} <IconExternal size={12} />
                    </a>
                  </>
                )}
              </p>
              {m.phrasings.length > 0 && (
                <div className="message__row">
                  <span className="message__label">Also counts</span>
                  <span className="chips">
                    {m.phrasings.map((p) => (
                      <span key={p} className="chip">
                        {p}
                      </span>
                    ))}
                  </span>
                </div>
              )}
              {m.wrong.length > 0 && (
                <div className="message__row">
                  <span className="message__label">Known wrong</span>
                  <span className="chips">
                    {m.wrong.map((p) => (
                      <span key={p} className="chip chip--wrong">
                        {p}
                      </span>
                    ))}
                  </span>
                </div>
              )}
              {m.history.length > 0 && (
                <details className="message__history">
                  <summary>
                    <IconHistory size={13} /> {m.history.length} earlier {m.history.length === 1 ? "version" : "versions"}
                  </summary>
                  <ol>
                    {[...m.history].reverse().map((h, i) => (
                      <li key={i}>
                        <span className="is-struck">{h.statement}</span>
                        <span className="muted">
                          {" "}
                          · {h.validFrom ? fmtDate(h.validFrom) : "—"} to {h.validTo ? fmtDate(h.validTo) : "—"}
                        </span>
                      </li>
                    ))}
                  </ol>
                </details>
              )}
            </li>
          ))}
        </ol>
      )}

      <h3 className="campaign__h">
        Tracked prompts <span className="muted">{tracked.length}</span>
      </h3>
      {tracked.length === 0 ? (
        <p className="muted">No prompts tracked for this campaign.</p>
      ) : (
        <ul className="prompts">
          {tracked.map((p) => (
            <li key={p.id}>
              <span>{p.text}</span>
              {p.purpose && <span className="muted">{p.purpose}</span>}
              {!p.active && <Badge>Paused</Badge>}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

/* ---------------------------------------------------------------- editor */

type Draft = {
  id?: string;
  key: string;
  subject: string;
  statement: string;
  url: string;
  validFrom: string;
  phrasings: string;
  wrong: string;
  /** the statement as saved, to say when a new version will be made */
  original?: string;
};

const lines = (s: string) =>
  s
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
let draftKey = 0;
const dateOnly = (iso: string | null | undefined) => (iso ? iso.slice(0, 10) : "");

function CampaignEditor({
  campaign,
  prompts,
  onClose,
  onSaved,
  onStale,
}: {
  campaign: Campaign | null;
  prompts: TrackedPrompt[];
  onClose: () => void;
  onSaved: (c: Campaign) => void;
  onStale: () => void;
}) {
  const toast = useToast();
  const [open, setOpen] = useState(true);
  const [name, setName] = useState(campaign?.name ?? "");
  const [goal, setGoal] = useState(campaign?.goal ?? "");
  const [status, setStatus] = useState(campaign?.status ?? "active");
  const [launchedOn, setLaunchedOn] = useState(dateOnly(campaign?.launchedOn) || new Date().toISOString().slice(0, 10));
  const [promptIds, setPromptIds] = useState<string[]>(campaign?.promptIds ?? []);
  const [messages, setMessages] = useState<Draft[]>(
    campaign?.messages.length
      ? campaign.messages.map((m) => ({
          id: m.id,
          key: m.id,
          subject: m.subject,
          statement: m.statement,
          url: m.url ?? "",
          validFrom: dateOnly(m.validFrom),
          phrasings: m.phrasings.join("\n"),
          wrong: m.wrong.join("\n"),
          original: m.statement,
        }))
      : [{ key: `new-${draftKey++}`, subject: "", statement: "", url: "", validFrom: "", phrasings: "", wrong: "" }],
  );
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stale, setStale] = useState(false);

  useEffect(() => {
    if (!open) {
      const t = window.setTimeout(onClose, 200);
      return () => window.clearTimeout(t);
    }
  }, [open, onClose]);

  const patch = (key: string, next: Partial<Draft>) => setMessages((ms) => ms.map((m) => (m.key === key ? { ...m, ...next } : m)));
  const problems = useMemo(() => {
    const p: string[] = [];
    if (!name.trim()) p.push("Give the campaign a name.");
    const filled = messages.filter((m) => m.subject.trim() || m.statement.trim());
    if (filled.length === 0) p.push("Add at least one fact.");
    if (filled.some((m) => !m.statement.trim())) p.push("Every fact needs a statement.");
    if (filled.some((m) => !m.subject.trim())) p.push("Every fact needs a subject.");
    if (messages.length > MAX_MESSAGES) p.push(`At most ${MAX_MESSAGES} facts.`);
    if (promptIds.length > MAX_PROMPTS) p.push(`At most ${MAX_PROMPTS} prompts.`);
    return p;
  }, [name, messages, promptIds]);

  const save = async () => {
    if (problems.length) {
      setError(problems[0]);
      return;
    }
    const input: CampaignInput = {
      name: name.trim(),
      goal: goal.trim(),
      status,
      launchedOn: launchedOn || null,
      promptIds,
      messages: messages
        .filter((m) => m.subject.trim() || m.statement.trim())
        .map((m) => ({
          ...(m.id ? { id: m.id } : {}),
          subject: m.subject.trim().slice(0, MAX_SUBJECT),
          statement: m.statement.trim().slice(0, MAX_STATEMENT),
          url: m.url.trim() || null,
          validFrom: m.validFrom || null,
          phrasings: lines(m.phrasings),
          wrong: lines(m.wrong),
        })),
      ...(campaign ? { revision: campaign.revision } : {}),
    };
    setSaving(true);
    setError(null);
    try {
      const res = campaign ? await api.updateCampaign(campaign.id, input) : await api.createCampaign(input);
      toast(campaign ? `Saved “${res.campaign.name}”.` : `Created “${res.campaign.name}”.`);
      onSaved(res.campaign);
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) setStale(true);
      else setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  };

  const toggle = (id: string, on: boolean) => setPromptIds((ids) => (on ? [...new Set([...ids, id])] : ids.filter((x) => x !== id)));

  return (
    <Dialog
      open={open}
      onOpenChange={setOpen}
      width={760}
      title={campaign ? `Edit “${campaign.name}”` : "New campaign"}
      description="Write each fact the way you want engines to say it. Changing a fact's statement keeps the old one in its history."
      closeOnBackdrop={false}
      footer={
        <>
          {stale && (
            <span className="editor__stale" role="alert">
              Someone changed this campaign since you opened it.{" "}
              <button type="button" className="link-btn" onClick={onStale}>
                Reload
              </button>
            </span>
          )}
          {error && !stale && (
            <span className="editor__error" role="alert">
              {error}
            </span>
          )}
          <Button variant="secondary" onClick={() => setOpen(false)}>
            Cancel
          </Button>
          <Button loading={saving} onClick={save} disabled={stale}>
            {campaign ? "Save changes" : "Create campaign"}
          </Button>
        </>
      }
    >
      <form
        className="editor"
        onSubmit={(e) => {
          e.preventDefault();
          void save();
        }}
      >
        <div className="editor__grid">
          <TextField label="Name" value={name} onChange={(e) => setName(e.target.value)} maxLength={MAX_SUBJECT} required data-autofocus />
          <TextField label="Launched on" type="date" value={launchedOn} onChange={(e) => setLaunchedOn(e.target.value)} />
        </div>
        <TextArea label="Goal" optional value={goal} onChange={(e) => setGoal(e.target.value)} minRows={2} maxRows={4} maxLength={MAX_STATEMENT} />
        <div className="field">
          <span className="field__label field__label--wide" id="campaign-status">
            Status
          </span>
          <SegmentedControl
            aria-labelledby="campaign-status"
            size="sm"
            value={status}
            onChange={setStatus}
            options={[
              { value: "active", label: "Active" },
              { value: "paused", label: "Paused" },
              { value: "draft", label: "Draft" },
            ]}
          />
        </div>

        <fieldset className="editor__set">
          <legend>
            Facts <span className="muted">{messages.length} of {MAX_MESSAGES}</span>
          </legend>
          {messages.map((m, i) => (
            <div key={m.key} className="editor__message">
              <div className="editor__message-head">
                <span className="editor__n">Fact {i + 1}</span>
                {messages.length > 1 && (
                  <Button variant="ghost" size="sm" icon={<IconTrash />} onClick={() => setMessages((ms) => ms.filter((x) => x.key !== m.key))}>
                    Remove
                  </Button>
                )}
              </div>
              <div className="editor__grid">
                <TextField label="Subject" placeholder="Pro plan price" value={m.subject} onChange={(e) => patch(m.key, { subject: e.target.value })} maxLength={MAX_SUBJECT} />
                <TextField label="True from" type="date" optional value={m.validFrom} onChange={(e) => patch(m.key, { validFrom: e.target.value })} />
              </div>
              <TextArea
                label="Statement"
                placeholder="Acme Pro costs $99 a month."
                value={m.statement}
                onChange={(e) => patch(m.key, { statement: e.target.value })}
                minRows={2}
                maxRows={5}
                maxLength={MAX_STATEMENT}
                counter
                hint={m.original && m.statement.trim() !== m.original ? "Saving makes this a new version; the old one moves into its history." : undefined}
              />
              <TextField label="Source page" optional placeholder="https://acme.example/pricing" value={m.url} onChange={(e) => patch(m.key, { url: e.target.value })} />
              <div className="editor__grid">
                <TextArea
                  label="Also counts as current"
                  optional
                  hint="One per line"
                  value={m.phrasings}
                  onChange={(e) => patch(m.key, { phrasings: e.target.value })}
                  minRows={2}
                  maxRows={4}
                />
                <TextArea
                  label="Known wrong claims"
                  optional
                  hint="One per line"
                  value={m.wrong}
                  onChange={(e) => patch(m.key, { wrong: e.target.value })}
                  minRows={2}
                  maxRows={4}
                />
              </div>
            </div>
          ))}
          <Button
            variant="secondary"
            size="sm"
            icon={<IconPlus />}
            disabled={messages.length >= MAX_MESSAGES}
            onClick={() => setMessages((ms) => [...ms, { key: `new-${draftKey++}`, subject: "", statement: "", url: "", validFrom: "", phrasings: "", wrong: "" }])}
          >
            Add a fact
          </Button>
        </fieldset>

        <fieldset className="editor__set">
          <legend>
            Prompts to track{" "}
            <span className="muted">
              {fmtInt(promptIds.length)} of {MAX_PROMPTS}
            </span>
          </legend>
          {prompts.length === 0 ? (
            <p className="muted">No tracked prompts yet. Add prompts in the host app first.</p>
          ) : (
            <div className="editor__prompts">
              {prompts.map((p) => (
                <Checkbox
                  key={p.id}
                  label={p.text}
                  description={[p.purpose, p.active ? null : "paused"].filter(Boolean).join(" · ") || undefined}
                  checked={promptIds.includes(p.id)}
                  disabled={!promptIds.includes(p.id) && promptIds.length >= MAX_PROMPTS}
                  onChange={(e) => toggle(p.id, e.target.checked)}
                />
              ))}
            </div>
          )}
        </fieldset>
      </form>
    </Dialog>
  );
}
