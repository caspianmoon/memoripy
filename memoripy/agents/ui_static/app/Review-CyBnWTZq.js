import{At as e,C as t,Dt as n,G as r,I as i,St as a,T as o,V as s,b as c,bt as l,f as u,kt as d,l as f,mt as p,n as m,q as h,r as g,v as _,vt as v,y,yt as b}from"./index-BZe8F3Jc.js";var x=e(),S=v();function C({decisions:e,onDecide:t,className:n}){let[r,i]=(0,x.useState)(()=>Object.fromEntries(e.map(e=>[e.id,{open:!e.collapsed}]))),a=(e,t)=>i(n=>({...n,[e]:{...n[e],...t}})),o=e.filter(e=>!r[e.id]?.answered).length,s=new Intl.NumberFormat(`en`).format(o),c=(n,r)=>{a(n.id,{answered:r===`primary`?n.primary:n.secondary}),t?.(n,r),window.setTimeout(()=>{i(t=>{let r={...t,[n.id]:{...t[n.id],gone:!0}},i=e.find(e=>e.id!==n.id&&!r[e.id]?.open&&!r[e.id]?.answered);return i&&(r[i.id]={...r[i.id],open:!0}),r})},1100)};return(0,S.jsxs)(S.Fragment,{children:[(0,S.jsx)(`style`,{href:`ui-decision-inbox-clean`,precedence:`default`,children:E}),(0,S.jsxs)(`section`,{className:[`ui-dic`,n].filter(Boolean).join(` `),"data-clear":o===0||void 0,children:[(0,S.jsx)(`header`,{className:`ui-dic__head`,"aria-live":`polite`,children:o>0?(0,S.jsxs)(S.Fragment,{children:[(0,S.jsx)(w,{}),(0,S.jsxs)(`span`,{children:[s,` `,o===1?`needs`:`need`,` your input`]})]}):(0,S.jsxs)(S.Fragment,{children:[(0,S.jsx)(T,{}),(0,S.jsx)(`span`,{children:`All caught up`})]})}),(0,S.jsxs)(`div`,{className:`ui-dic__card`,children:[e.map(e=>{let t=r[e.id]??{open:!0};return(0,S.jsx)(`div`,{className:`ui-dic__row`,"data-gone":t.gone||void 0,inert:t.gone,children:(0,S.jsx)(`div`,{className:`ui-dic__row-inner`,children:(0,S.jsxs)(`div`,{className:`ui-dic__item`,"data-open":t.open||void 0,"data-answered":t.answered?!0:void 0,children:[t.open?(0,S.jsx)(`p`,{className:`ui-dic__title`,dir:`auto`,children:e.title}):(0,S.jsx)(`button`,{type:`button`,className:`ui-dic__title ui-dic__title--folded`,dir:`auto`,title:e.title,onClick:()=>a(e.id,{open:!0}),children:e.title}),(0,S.jsx)(`div`,{className:`ui-dic__body`,"data-open":t.open||void 0,children:(0,S.jsxs)(`div`,{className:`ui-dic__body-inner`,children:[e.detail&&(0,S.jsx)(`p`,{className:`ui-dic__detail`,dir:`auto`,children:e.detail}),(0,S.jsx)(`div`,{className:`ui-dic__actions`,children:t.answered?(0,S.jsxs)(`span`,{className:`ui-dic__done`,role:`status`,children:[(0,S.jsx)(T,{}),(0,S.jsx)(`span`,{dir:`auto`,children:t.answered})]}):(0,S.jsxs)(S.Fragment,{children:[(0,S.jsx)(`button`,{type:`button`,className:`ui-dic__btn ui-dic__btn--primary`,dir:`auto`,onClick:()=>c(e,`primary`),children:e.primary}),(0,S.jsx)(`button`,{type:`button`,className:`ui-dic__btn`,dir:`auto`,onClick:()=>c(e,`secondary`),children:e.secondary})]})})]})})]})})},e.id)}),(0,S.jsx)(`p`,{className:`ui-dic__empty`,children:`Nothing waiting on you – new decisions show up here.`})]})]})]})}var w=()=>(0,S.jsxs)(`svg`,{className:`ui-dic__glyph`,viewBox:`0 0 16 16`,width:`16`,height:`16`,"aria-hidden":`true`,children:[(0,S.jsx)(`path`,{d:`M6.7 2.3a1.5 1.5 0 0 1 2.6 0l5.4 9.4A1.5 1.5 0 0 1 13.4 14H2.6a1.5 1.5 0 0 1-1.3-2.3Z`,fill:`currentColor`}),(0,S.jsx)(`path`,{className:`ui-dic__cut`,d:`M8 5.8v3.2`,strokeWidth:`1.4`,strokeLinecap:`round`,fill:`none`}),(0,S.jsx)(`circle`,{className:`ui-dic__cut-dot`,cx:`8`,cy:`11.3`,r:`0.8`})]}),T=()=>(0,S.jsxs)(`svg`,{className:`ui-dic__glyph`,viewBox:`0 0 16 16`,width:`16`,height:`16`,"aria-hidden":`true`,children:[(0,S.jsx)(`circle`,{cx:`8`,cy:`8`,r:`6.5`,fill:`currentColor`}),(0,S.jsx)(`path`,{className:`ui-dic__cut`,d:`m5.3 8.2 1.8 1.8 3.6-3.8`,fill:`none`,strokeWidth:`1.4`,strokeLinecap:`round`,strokeLinejoin:`round`})]}),E=`
/* Colors and motion as variables – override them on .ui-dic */
.ui-dic {
  --ui-dic-card: var(--aui-surface, #ffffff);
  --ui-dic-strong: var(--aui-ink, #000000);
  --ui-dic-ink: var(--aui-ink, rgba(0, 0, 0, 0.88));
  --ui-dic-text: var(--aui-muted, rgba(0, 0, 0, 0.61));
  --ui-dic-muted: var(--aui-muted, rgba(0, 0, 0, 0.45));
  --ui-dic-faint: var(--aui-placeholder, rgba(0, 0, 0, 0.27));
  --ui-dic-line: var(--aui-border, rgba(0, 0, 0, 0.06));
  --ui-dic-wash: var(--aui-subtle, rgba(0, 0, 0, 0.03));
  --ui-dic-alert: var(--aui-amber, #e8b000);
  --ui-dic-ok: var(--aui-success, #1e8a4f);
  --ui-dic-ok-bg: color-mix(in srgb, var(--aui-green, #5fc88a) 8%, transparent);
  --ui-dic-solid: var(--aui-primary, rgba(0, 0, 0, 0.88));
  --ui-dic-solid-hover: rgba(0, 0, 0, 0.8);
  --ui-dic-on-solid: var(--aui-on-primary, #fcfcfc);
  /* Strokes are shadows: a 0.5px hairline plus a soft lift */
  --ui-dic-shadow: 0 0 0 0.5px rgba(0, 0, 0, 0.06), 0 1px 1px -1px rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.05);
  --ui-dic-shadow-hover: 0 0 0 0.5px rgba(0, 0, 0, 0.1), 0 1px 1px -1px rgba(0, 0, 0, 0.12), 0 1px 3px 0 rgba(0, 0, 0, 0.07);
  --ui-dic-focus: var(--aui-focus, rgba(0, 96, 226, 0.7));
  --ui-dic-ease: var(--aui-ease, cubic-bezier(0.22, 1, 0.36, 1));
  box-sizing: border-box;
  container-type: inline-size;
  width: 100%;
  max-width: 440px;
  overflow: hidden;
  /* One white card – the edge is a shadow, not a border */
  border-radius: var(--aui-radius-lg, 10px);
  background: var(--ui-dic-card);
  box-shadow: var(--aui-shadow-card, var(--ui-dic-shadow));
  font-family: var(--aui-font, "Inter", "InterVariable", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif);
  font-size: 13px;
  font-weight: 400;
  line-height: 20px;
  color: var(--ui-dic-ink);
  text-align: left;
  -webkit-font-smoothing: antialiased;
}
.ui-dic *, .ui-dic *::before, .ui-dic *::after { box-sizing: border-box; }
:where(.ui-dic) button { margin: 0; padding: 0; border: 0; background: none; font: inherit; color: inherit; cursor: pointer; -webkit-tap-highlight-color: transparent; }
:where(.ui-dic) svg { display: block; flex: none; }
.ui-dic button:focus-visible { outline: 2px solid var(--ui-dic-focus); outline-offset: 2px; }

.ui-dic__glyph { width: 16px; height: 16px; }
.ui-dic__cut { stroke: var(--ui-dic-card); }
.ui-dic__cut-dot { fill: var(--ui-dic-card); }

/* The heading row at the top of the card: an amber mark while something waits, a green one when all is done */
.ui-dic__head {
  display: flex;
  align-items: center;
  gap: 8px;
  height: 44px;
  padding: 0 16px;
  border-bottom: 0.5px solid var(--ui-dic-line);
  font-size: 13px;
  font-weight: 500;
  line-height: 20px;
  color: var(--ui-dic-ink);
}
.ui-dic__head .ui-dic__glyph { color: var(--ui-dic-alert); animation: ui-dic-pop 360ms var(--ui-dic-ease) both; }
.ui-dic[data-clear] .ui-dic__head .ui-dic__glyph { color: var(--ui-dic-ok); }
.ui-dic__head span { animation: ui-dic-in 320ms var(--ui-dic-ease) both; }

/* Rows fold away with a height transition once answered */
.ui-dic__row {
  display: grid;
  grid-template-rows: 1fr;
  transition: grid-template-rows 460ms var(--ui-dic-ease), opacity 300ms ease;
}
.ui-dic__row[data-gone] { grid-template-rows: 0fr; opacity: 0; }
.ui-dic__row-inner { min-height: 0; overflow: hidden; }
.ui-dic__row + .ui-dic__row .ui-dic__item { border-top: 0.5px solid var(--ui-dic-line); }
.ui-dic__row[data-gone] + .ui-dic__row .ui-dic__item { border-top-color: transparent; }

.ui-dic__item { padding: 14px 16px 16px; }
.ui-dic__item:not([data-open]) { padding: 0; }
.ui-dic__title {
  display: block;
  width: 100%;
  margin: 0;
  font-size: 13px;
  font-weight: 500;
  line-height: 20px;
  text-align: start;
  color: var(--ui-dic-strong);
  overflow-wrap: anywhere;
}
/* A folded decision: one muted line that opens on click */
:where(.ui-dic) .ui-dic__title--folded {
  /* Still one line however long the title – it opens in full on click */
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  padding: 14px 16px;
  font-weight: 400;
  color: var(--ui-dic-muted);
  transition: color 140ms ease, background-color 140ms ease;
}
.ui-dic__title--folded:hover { background: var(--ui-dic-wash); color: var(--ui-dic-ink); }
.ui-dic button.ui-dic__title--folded:focus-visible { outline-offset: -2px; }

.ui-dic__body {
  display: grid;
  grid-template-rows: 0fr;
  transition: grid-template-rows 420ms var(--ui-dic-ease);
}
.ui-dic__body[data-open] { grid-template-rows: 1fr; }
/* Room around the buttons so the clipping for the fold never cuts their focus ring and shadow */
.ui-dic__body-inner {
  min-height: 0;
  overflow: hidden;
  margin: 0 -4px -4px;
  padding: 0 4px 4px;
}
.ui-dic__detail {
  margin: 2px 0 0;
  font-size: 13px;
  line-height: 20px;
  color: var(--ui-dic-text);
  white-space: pre-line;
  overflow-wrap: anywhere;
}
.ui-dic__actions {
  display: flex;
  align-items: center;
  /* Long or translated answers go on a second line instead of out of the card */
  flex-wrap: wrap;
  gap: 8px;
  min-height: 28px;
  margin-top: 12px;
}

/* Secondary: white with the card's hairline shadow */
.ui-dic__btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  max-width: 100%;
  min-height: 28px;
  padding: 4px 10px;
  border-radius: calc(var(--aui-radius, 7px) - 1px);
  text-align: center;
  overflow-wrap: anywhere;
  font-size: 13px;
  font-weight: 500;
  line-height: 20px;
  transition: background-color 140ms ease, box-shadow 140ms ease, transform 160ms var(--ui-dic-ease);
}
:where(.ui-dic) .ui-dic__btn { background: var(--ui-dic-card); box-shadow: var(--ui-dic-shadow); color: var(--ui-dic-strong); }
.ui-dic__btn:hover { box-shadow: var(--ui-dic-shadow-hover); }
.ui-dic__btn:active { transform: scale(0.97); }
/* Primary: a dark chip */
:where(.ui-dic) .ui-dic__btn--primary { background: var(--ui-dic-solid); box-shadow: none; color: var(--ui-dic-on-solid); }
.ui-dic__btn--primary:hover { background: var(--ui-dic-solid-hover); box-shadow: none; }

/* The answer: a minimal green fill in the place of the buttons */
.ui-dic__done {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  max-width: 100%;
  min-height: 28px;
  padding: 4px 10px 4px 8px;
  border-radius: calc(var(--aui-radius-sm, 5px) + 1px);
  background: var(--ui-dic-ok-bg);
  font-size: 13px;
  font-weight: 500;
  line-height: 20px;
  color: var(--ui-dic-ok);
  overflow-wrap: anywhere;
  animation: ui-dic-in 360ms var(--ui-dic-ease);
}
.ui-dic__done > span { min-width: 0; }

.ui-dic__empty {
  display: none;
  margin: 0;
  padding: 14px 16px;
  font-size: 13px;
  line-height: 20px;
  color: var(--ui-dic-muted);
}
.ui-dic[data-clear] .ui-dic__empty { display: block; animation: ui-dic-in 420ms var(--ui-dic-ease) 300ms both; }

@keyframes ui-dic-in {
  from { opacity: 0; transform: translateY(3px); }
}
@keyframes ui-dic-pop {
  from { opacity: 0; transform: scale(0.6); }
}

/* Narrow cards (phones) */
@container (max-width: 340px) {
  .ui-dic__head { padding: 0 14px; }
  .ui-dic__item { padding: 12px 14px 14px; }
  :where(.ui-dic) .ui-dic__title--folded { padding: 14px 14px; }
  .ui-dic__empty { padding: 14px; }
}
/* Touch screens: bigger tap targets */
@media (pointer: coarse) {
  .ui-dic__btn, .ui-dic__done { min-height: 36px; padding: 8px 14px; }
  .ui-dic__done { padding: 8px 14px 8px 12px; }
  .ui-dic__actions { min-height: 36px; }
  :where(.ui-dic) .ui-dic__title--folded { padding-top: 14px; padding-bottom: 14px; }
}

@media (prefers-reduced-motion: reduce) {
  .ui-dic__row, .ui-dic__body { transition: none; }
  .ui-dic__done, .ui-dic__empty, .ui-dic__head .ui-dic__glyph, .ui-dic__head span { animation: none !important; }
}

/* Dark mode: follows a .dark class or data-theme="dark" on any ancestor, e.g. <html> */
:where(.dark, [data-theme="dark"]) .ui-dic {
  --ui-dic-card: var(--aui-surface, #1c1c1e);
  --ui-dic-strong: var(--aui-ink, #ffffff);
  --ui-dic-ink: var(--aui-ink, rgba(255, 255, 255, 0.9));
  --ui-dic-text: var(--aui-muted, rgba(255, 255, 255, 0.62));
  --ui-dic-muted: var(--aui-muted, rgba(255, 255, 255, 0.46));
  --ui-dic-faint: var(--aui-placeholder, rgba(255, 255, 255, 0.3));
  --ui-dic-line: var(--aui-border, rgba(255, 255, 255, 0.08));
  --ui-dic-wash: var(--aui-subtle, rgba(255, 255, 255, 0.04));
  --ui-dic-alert: var(--aui-amber, #e6c24d);
  --ui-dic-ok: var(--aui-green, #5fc88a);
  --ui-dic-ok-bg: color-mix(in srgb, var(--aui-green, #7dcf9f) 14%, transparent);
  /* The primary inverts: a light chip with dark text */
  --ui-dic-solid: var(--aui-primary, rgba(255, 255, 255, 0.9));
  --ui-dic-solid-hover: rgba(255, 255, 255, 0.82);
  --ui-dic-on-solid: var(--aui-on-primary, #161618);
  --ui-dic-shadow: 0 0 0 0.5px rgba(255, 255, 255, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.4);
  --ui-dic-shadow-hover: 0 0 0 0.5px rgba(255, 255, 255, 0.16), 0 1px 2px 0 rgba(0, 0, 0, 0.4);
  --ui-dic-focus: var(--aui-focus, rgba(77, 141, 255, 0.8));
}
`,D={proposed:{label:`Agent asked to remember`,tone:`info`,what:`An agent wanted to save this. It is kept only if you approve it.`},quarantined:{label:`Quarantined`,tone:`danger`,what:`Instructions from web pages or tools, and claims about you that only you can make.`},unresolved:{label:`Unresolved`,tone:`warning`,what:`Not sure enough to save on its own, or at odds with what it already knows.`},deferred:{label:`Deferred`,tone:`neutral`,what:`Waiting for more evidence before it is saved.`}};function O(e){return e.state===`quarantined`?{primary:`Dismiss`,secondary:`Approve anyway`,primaryAction:`dismiss`,secondaryAction:`approve`}:e.state===`proposed`?{primary:`Remember it`,secondary:`Dismiss`,primaryAction:`approve`,secondaryAction:`dismiss`}:{primary:`Approve`,secondary:`Dismiss`,primaryAction:`approve`,secondaryAction:`dismiss`}}var k=[`proposed`,`quarantined`,`unresolved`,`deferred`],A=e=>e in D?e:`deferred`,j={quarantined:`Instructions found in pages engines cited. Text from the web never becomes your brand's truth.`,unresolved:`Claims Memoripy couldn't check against your campaigns on its own.`,deferred:`Said once, by one engine. Waiting for more answers before it counts.`};function M({projects:e}){let v=d(),w=b(),T=!v.canEdit,E=a(e=>n.review(e),`review`),M=r(),[N,P]=(0,x.useState)({}),F=(0,x.useMemo)(()=>Object.fromEntries(e.map(e=>[e.id,e.name])),[e]),I=E.data?.items??[],L=(0,x.useMemo)(()=>I.map((e,t)=>({id:e.id,collapsed:t>=3,title:e.statement,detail:e.reason,primary:O(e).primary,secondary:O(e).secondary})),[I]),R=(0,x.useMemo)(()=>{let e={proposed:0,quarantined:0,unresolved:0,deferred:0};for(let t of I)N[t.id]||(e[A(t.state)]+=1);return e},[I,N]),z=async(e,t)=>{let r=I.find(t=>t.id===e.id);if(!r)return;let i=O(r),a=t===`primary`?i.primaryAction:i.secondaryAction;P(t=>({...t,[e.id]:a}));try{let t=await n.decide(e.id,a);if(!t.ok)throw Error(t.error??`Couldn't save that decision.`);M(a===`approve`?r.state===`proposed`?`Remembered.`:`Approved. It's a memory now.`:`Dismissed. It won't be remembered.`),l()}catch(t){P(t=>{let n={...t};return delete n[e.id],n}),M(t.message,`error`)}};return(0,S.jsxs)(`div`,{className:`page page--review`,children:[(0,S.jsx)(g,{title:`Review`,description:w.aeo?`Memoripy holds back anything it can't trust instead of saving it. Nothing here counts toward what engines say about ${w.brand} until someone approves it.`:`Memoripy holds back anything it can't trust instead of saving it. Nothing here reaches an agent until you approve it.`}),(0,S.jsx)(`ul`,{className:`review-kinds`,"aria-label":`Why items are held back`,children:k.filter(e=>e!==`proposed`||R.proposed>0||I.some(e=>e.state===`proposed`)).map(e=>(0,S.jsxs)(`li`,{className:`review-kinds__item`,children:[(0,S.jsxs)(`div`,{className:`review-kinds__top`,children:[(0,S.jsx)(h,{tone:D[e].tone,dot:!0,children:D[e].label}),(0,S.jsx)(`span`,{className:`review-kinds__n`,children:R[e]})]}),(0,S.jsx)(`p`,{children:w.aeo&&j[e]||D[e].what})]},e))}),E.error&&!E.data?(0,S.jsx)(m,{error:E.error,onRetry:E.reload}):E.data?I.length===0?(0,S.jsx)(_,{icon:(0,S.jsx)(p,{}),title:`Nothing to review`,text:`When Memoripy holds something back, it waits here for you.`}):(0,S.jsxs)(`div`,{className:`review-grid`,children:[T?(0,S.jsxs)(`section`,{className:`review-readonly`,"aria-labelledby":`ro-h`,children:[(0,S.jsxs)(`h2`,{id:`ro-h`,className:`section__title`,children:[I.length,` waiting for an editor`]}),(0,S.jsx)(`p`,{className:`muted`,children:`You can see what was held back. Someone who can edit this brand approves or dismisses it.`}),(0,S.jsx)(`ul`,{children:I.map(e=>(0,S.jsxs)(`li`,{children:[(0,S.jsx)(`span`,{className:`review-readonly__statement`,children:e.statement}),(0,S.jsx)(`span`,{className:`muted`,children:e.reason})]},e.id))})]}):(0,S.jsx)(C,{decisions:L,onDecide:(e,t)=>void z(e,t),className:`review-inbox`}),(0,S.jsxs)(`section`,{className:`evidence-list`,"aria-labelledby":`saw-h`,children:[(0,S.jsx)(`h2`,{id:`saw-h`,className:`section__title`,children:w.aeo?`Where it came from`:`What the agent saw`}),(0,S.jsx)(`ul`,{children:I.map(e=>(0,S.jsxs)(t,{as:`li`,className:`held`,"data-decided":N[e.id]||void 0,children:[(0,S.jsxs)(`div`,{className:`held__top`,children:[N[e.id]?(0,S.jsx)(h,{tone:N[e.id]===`approve`?`success`:`neutral`,children:N[e.id]===`approve`?`Approved`:`Dismissed`}):(0,S.jsx)(h,{tone:D[A(e.state)].tone,dot:!0,children:D[A(e.state)].label}),(0,S.jsx)(`span`,{className:`held__src`,children:s(e.source_class,i)}),(0,S.jsxs)(`span`,{className:`held__meta`,children:[e.project_id&&(0,S.jsx)(u,{id:e.project_id,name:F[e.project_id]}),(0,S.jsx)(f,{app:e.app}),(0,S.jsx)(`time`,{dateTime:e.occurred_at,children:o(e.occurred_at)})]})]}),(0,S.jsx)(`p`,{className:`held__statement`,children:e.statement}),e.excerpt&&e.excerpt.trim()!==e.statement.trim()&&(0,S.jsx)(`pre`,{className:`held__excerpt${e.source_class===`web_page`||e.source_class===`tool_output`?` held__excerpt--external`:``}`,children:e.excerpt})]},e.id))})]})]}):(0,S.jsxs)(y,{label:`Loading review items`,className:`review-grid`,children:[(0,S.jsx)(c,{height:320,radius:12}),(0,S.jsx)(c,{height:320,radius:12})]})]})}export{M as ReviewScreen};