import{A as e,At as t,B as n,C as r,D as i,Dt as a,E as o,G as s,J as c,K as l,S as u,St as d,Z as f,b as p,bt as m,ht as h,k as g,kt as _,l as v,n as y,nt as b,pt as x,q as S,r as C,rt as w,t as T,v as E,vt as D,w as O,x as k,xt as A,y as j,yt as M}from"./index-BZe8F3Jc.js";import{t as N}from"./switch-clean-CZBUvSy0.js";import{t as P}from"./thinking-loader-clean-8XCs3F1t.js";var F=t(),I=D();function L({items:e,expanded:t,defaultExpanded:n,onExpandedChange:r,selected:i,defaultSelected:a=null,onSelect:o,guides:s=!0,emptyText:c=`Empty`,"aria-label":l,"aria-labelledby":u,className:d}){let f=(0,F.useId)(),p=(0,F.useRef)(null),m=(0,F.useRef)(new Map),{roots:h,byId:g}=(0,F.useMemo)(()=>R(e),[e]),[_,v]=(0,F.useState)(()=>Array.isArray(n)?n:[]),y=t===void 0?_:Array.isArray(t)?t:[],b=(0,F.useMemo)(()=>new Set(y.map(String)),[y]),[x,S]=(0,F.useState)(a),C=i===void 0?x:i,[w,T]=(0,F.useState)(null),E=(0,F.useRef)(new Set),D=(0,F.useMemo)(()=>{let e=[],t=n=>{for(let r of n)e.push(r),r.kids&&b.has(r.id)&&t(r.kids)};return t(h),e},[h,b]),O=D.filter(e=>!e.node.disabled),k=(e,n)=>{if(b.has(e)===n)return;let i=n?[...y,e]:y.filter(t=>String(t)!==e);t===void 0&&v(i),r?.(i)},A=e=>{let n=e.filter(e=>!b.has(e));if(!n.length)return;let i=[...y,...n];t===void 0&&v(i),r?.(i)},j=e=>{e.node.disabled||(i===void 0&&S(e.id),o?.(e.id,e.node))},M=e=>{e&&m.current.get(e)?.focus()},N=(O.find(e=>e.id===w)??O.find(e=>e.id===C)??O[0])?.id;(0,F.useEffect)(()=>{let e=document.activeElement;if(!e||!p.current?.contains(e)||e.getAttribute(`role`)!==`treeitem`)return;let t=e.dataset.id,n=new Set(D.map(e=>e.id));if(!(t&&n.has(t))){for(;t&&!n.has(t);)t=g.get(t)?.parent;t&&M(t)}},[D,g]);let P=(0,F.useRef)({text:``,at:0}),L=(e,t)=>{let n=Date.now(),r=P.current;r.text=n-r.at>700?e:r.text+e,r.at=n;let i=r.text.toLocaleLowerCase(),a=[...i].every(e=>e===i[0]),o=a?i[0]:i,s=a?t+1:t;for(let e=0;e<O.length;e++){let t=O[(s+e+O.length)%O.length];if(String(t.node.label??``).trimStart().toLocaleLowerCase().startsWith(o))return M(t.id)}},V=e=>{let t=e.target;if(t.getAttribute(`role`)!==`treeitem`||e.ctrlKey||e.metaKey||e.altKey)return;let n=g.get(t.dataset.id??``);if(!n)return;let r=O.indexOf(n),i=p.current?getComputedStyle(p.current).direction===`rtl`:!1,a=i?`ArrowLeft`:`ArrowRight`,o=i?`ArrowRight`:`ArrowLeft`,s=n.kids!==null&&b.has(n.id),c=!0;switch(e.key){case`ArrowDown`:M(O[r+1]?.id);break;case`ArrowUp`:M(r>0?O[r-1].id:void 0);break;case`Home`:M(O[0]?.id);break;case`End`:M(O[O.length-1]?.id);break;case a:n.kids&&!n.node.disabled&&(s?M(n.kids.find(e=>!e.node.disabled)?.id):k(n.id,!0));break;case o:s?k(n.id,!1):M(n.parent??void 0);break;case`Enter`:j(n),n.kids&&!n.node.disabled&&k(n.id,!s);break;case` `:j(n);break;case`*`:{let e=n.parent?g.get(n.parent)?.kids??[]:h;A(e.filter(e=>e.kids&&!e.node.disabled).map(e=>e.id));break}default:e.key.length===1&&/\S/.test(e.key)?L(e.key,r):c=!1}c&&e.preventDefault()},H=e=>e.map(e=>{let t=e.kids!==null,n=t&&b.has(e.id);n&&E.current.add(e.id);let r=!!e.node.disabled,i=`${f}-l${e.n}`,a=`${f}-m${e.n}`,o=n&&e.node.openIcon!=null?e.node.openIcon:e.node.icon;return(0,I.jsxs)(`li`,{ref:t=>{t?m.current.set(e.id,t):m.current.delete(e.id)},role:`treeitem`,className:`ui-tvc__item`,"data-id":e.id,"aria-level":e.depth+1,"aria-posinset":e.pos,"aria-setsize":e.size,"aria-expanded":t?n:void 0,"aria-selected":e.id===C,"aria-disabled":r||void 0,"aria-labelledby":i,"aria-describedby":e.node.meta==null?void 0:a,tabIndex:e.id===N?0:-1,onFocus:t=>{t.target===t.currentTarget&&T(e.id)},children:[(0,I.jsxs)(`div`,{className:`ui-tvc__row`,style:{"--ui-tvc-d":e.depth},onMouseDown:r?e=>e.preventDefault():void 0,onClick:()=>{r||(j(e),t&&k(e.id,!n))},children:[(0,I.jsx)(`span`,{className:`ui-tvc__chev`,"aria-hidden":`true`,onClick:t?t=>{t.stopPropagation(),r||k(e.id,!n)}:void 0,children:t&&(0,I.jsx)(z,{})}),o!=null&&(0,I.jsx)(`span`,{className:`ui-tvc__icon`,"aria-hidden":`true`,children:o}),(0,I.jsx)(`span`,{className:`ui-tvc__label`,id:i,dir:`auto`,title:e.node.label,children:e.node.label}),e.node.meta!=null&&(0,I.jsx)(`span`,{className:`ui-tvc__meta`,id:a,dir:`auto`,children:e.node.meta})]}),t&&(0,I.jsx)(`div`,{className:`ui-tvc__fold`,"data-open":n||void 0,children:(0,I.jsx)(`ul`,{role:`group`,className:`ui-tvc__group`,style:{"--ui-tvc-d":e.depth+1},children:(n||E.current.has(e.id))&&(e.kids.length?H(e.kids):(0,I.jsx)(`li`,{role:`none`,className:`ui-tvc__empty`,style:{"--ui-tvc-d":e.depth+1},children:c}))})})]},e.id)});return(0,I.jsxs)(`ul`,{ref:p,role:`tree`,"aria-label":l,"aria-labelledby":u,className:[`ui-tvc`,d].filter(Boolean).join(` `),"data-guides":s||void 0,onKeyDown:V,children:[(0,I.jsx)(`style`,{href:`ui-tree-view-clean`,precedence:`default`,children:B}),H(h)]})}function R(e){let t=new Map,n=0,r=(e,i,a)=>{let o=[];for(let r of Array.isArray(e)?e:[]){if(!r||r.id==null)continue;let e=String(r.id);if(t.has(e))continue;let s={node:r,id:e,n:n++,depth:i,parent:a,pos:0,size:0,kids:null};t.set(e,s),o.push(s)}return o.forEach((e,t)=>{e.pos=t+1,e.size=o.length,e.kids=Array.isArray(e.node.children)?r(e.node.children,i+1,e.id):null}),o};return{roots:r(e,0,null),byId:t}}var z=()=>(0,I.jsx)(`svg`,{width:`12`,height:`12`,viewBox:`0 0 24 24`,fill:`none`,"aria-hidden":`true`,children:(0,I.jsx)(`path`,{d:`M9 6c0 0 6 4.42 6 6s-6 6-6 6`,stroke:`currentColor`,strokeWidth:`2`,strokeLinecap:`round`,strokeLinejoin:`round`})}),B=`
/* Colors and motion as variables – override them on .ui-tvc (see Theming in the docs) */
.ui-tvc {
  --ui-tvc-ink: var(--aui-ink, rgba(0, 0, 0, 0.88));
  --ui-tvc-icon: var(--aui-muted, rgba(0, 0, 0, 0.447));
  --ui-tvc-meta: var(--aui-muted, rgba(0, 0, 0, 0.45));
  --ui-tvc-faint: var(--aui-placeholder, rgba(0, 0, 0, 0.27));
  --ui-tvc-wash: rgba(0, 0, 0, 0.03);
  --ui-tvc-fill: rgba(0, 0, 0, 0.06);
  --ui-tvc-guide: rgba(0, 0, 0, 0.07);
  --ui-tvc-guide-on: rgba(0, 0, 0, 0.2);
  --ui-tvc-focus: var(--aui-focus, rgba(0, 96, 226, 0.7));
  --ui-tvc-ease: var(--aui-ease, cubic-bezier(0.25, 0.9, 0.3, 1));
  /* Sizes: 28px rows, 16px per level */
  --ui-tvc-h: 28px;
  --ui-tvc-pad: 6px;
  --ui-tvc-indent: 16px;
  --ui-tvc-chev: 16px;
  --ui-tvc-r: var(--aui-radius, 6px);

  display: block;
  box-sizing: border-box;
  min-width: 0;
  margin: 0;
  padding: 0;
  list-style: none;
  font-family: var(--aui-font, "Inter", "InterVariable", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif);
  font-size: 13px;
  font-weight: 400;
  line-height: 20px;
  color: var(--ui-tvc-ink);
  -webkit-font-smoothing: antialiased;
}
.ui-tvc *, .ui-tvc *::before, .ui-tvc *::after { box-sizing: border-box; }
.ui-tvc__group { position: relative; min-height: 0; margin: 0; padding: 0; list-style: none; overflow: hidden; }
.ui-tvc__item { display: block; margin: 0; padding: 0; }

/* A row: chevron, glyph, name, meta – one fixed height; deeper levels indent (at most to 45% of the width) */
.ui-tvc__row {
  display: flex;
  align-items: center;
  gap: 4px;
  height: var(--ui-tvc-h);
  padding-inline: calc(var(--ui-tvc-pad) + min(var(--ui-tvc-d, 0) * var(--ui-tvc-indent), 45%)) var(--ui-tvc-pad);
  overflow: hidden;
  border-radius: var(--ui-tvc-r);
  cursor: pointer;
  -webkit-user-select: none;
  user-select: none;
  -webkit-tap-highlight-color: transparent;
  transition: background-color 90ms ease;
}
.ui-tvc__item[aria-selected="true"] > .ui-tvc__row { background: var(--ui-tvc-fill); }
@media (hover: hover) {
  .ui-tvc__item:not([aria-selected="true"]):not([aria-disabled="true"]) > .ui-tvc__row:hover { background: var(--ui-tvc-wash); }
  .ui-tvc__row:hover .ui-tvc__chev { color: var(--ui-tvc-meta); }
}
.ui-tvc__item[aria-disabled="true"] > .ui-tvc__row { opacity: 0.4; cursor: not-allowed; }

/* The ring sits on the row, inside it – never around the open branch below */
.ui-tvc__item:focus { outline: none; }
.ui-tvc__item:focus-visible > .ui-tvc__row { outline: 2px solid var(--ui-tvc-focus); outline-offset: -2px; }

.ui-tvc__chev {
  display: grid;
  flex: none;
  place-items: center;
  width: var(--ui-tvc-chev);
  height: var(--ui-tvc-chev);
  color: var(--ui-tvc-faint);
  transition: transform 200ms var(--ui-tvc-ease), color 90ms ease;
}
.ui-tvc__chev svg { display: block; }
.ui-tvc__chev:dir(rtl) svg { transform: scaleX(-1); }
.ui-tvc__item[aria-expanded="true"] > .ui-tvc__row > .ui-tvc__chev { transform: rotate(90deg); }
.ui-tvc__item[aria-expanded="true"] > .ui-tvc__row > .ui-tvc__chev:dir(rtl) { transform: rotate(-90deg); }

.ui-tvc__icon { display: grid; flex: none; place-items: center; width: 16px; height: 16px; margin-inline-end: 4px; overflow: hidden; color: var(--ui-tvc-icon); }
.ui-tvc__icon svg, .ui-tvc__icon img { display: block; width: 100%; height: 100%; object-fit: contain; }
.ui-tvc__item[aria-selected="true"] > .ui-tvc__row .ui-tvc__icon { color: var(--ui-tvc-ink); }

/* Long names end in … – the full name on hover */
.ui-tvc__label { flex: 1 1 auto; min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.ui-tvc__meta {
  flex: none;
  max-width: 45%;
  margin-inline-start: 8px;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  font-size: 12px;
  line-height: 16px;
  color: var(--ui-tvc-meta);
  font-variant-numeric: tabular-nums;
}

/* A branch grows and shrinks in height; closed, its rows are hidden from the keyboard and screen readers too */
.ui-tvc__fold {
  display: grid;
  grid-template-rows: 0fr;
  visibility: hidden;
  transition: grid-template-rows 220ms var(--ui-tvc-ease), visibility 0s linear 220ms;
}
.ui-tvc__fold[data-open] { grid-template-rows: 1fr; visibility: visible; transition: grid-template-rows 220ms var(--ui-tvc-ease), visibility 0s; }

/* Guides: a thin line under each open branch's chevron – darker where the selected row is */
.ui-tvc[data-guides] .ui-tvc__group::before {
  content: "";
  position: absolute;
  top: 2px;
  bottom: 2px;
  inset-inline-start: calc(var(--ui-tvc-pad) + min((var(--ui-tvc-d) - 1) * var(--ui-tvc-indent), 45%) + var(--ui-tvc-chev) / 2 - 0.5px);
  width: 1px;
  background: var(--ui-tvc-guide);
  pointer-events: none;
  transition: background-color 160ms ease;
}
.ui-tvc[data-guides] .ui-tvc__group:has(> .ui-tvc__item[aria-selected="true"])::before { background: var(--ui-tvc-guide-on); }

.ui-tvc__empty {
  display: flex;
  align-items: center;
  height: var(--ui-tvc-h);
  padding-inline: calc(var(--ui-tvc-pad) + min(var(--ui-tvc-d, 0) * var(--ui-tvc-indent), 45%) + var(--ui-tvc-chev) + 4px) var(--ui-tvc-pad);
  font-size: 12px;
  color: var(--ui-tvc-faint);
  white-space: nowrap;
}

/* Touch screens: rows at least 36px tall */
@media (pointer: coarse) {
  .ui-tvc { --ui-tvc-h: 36px; --ui-tvc-indent: 18px; }
}
@media (prefers-reduced-motion: reduce) {
  .ui-tvc__row, .ui-tvc__chev, .ui-tvc__fold, .ui-tvc__fold[data-open], .ui-tvc[data-guides] .ui-tvc__group::before { transition: none; }
}

/* Dark mode: follows a .dark class or data-theme="dark" on any ancestor, e.g. <html> */
:where(.dark, [data-theme="dark"]) .ui-tvc {
  --ui-tvc-ink: var(--aui-ink, rgba(255, 255, 255, 0.9));
  --ui-tvc-icon: var(--aui-muted, rgba(255, 255, 255, 0.46));
  --ui-tvc-meta: var(--aui-muted, rgba(255, 255, 255, 0.45));
  --ui-tvc-faint: var(--aui-placeholder, rgba(255, 255, 255, 0.28));
  --ui-tvc-wash: rgba(255, 255, 255, 0.04);
  --ui-tvc-fill: rgba(255, 255, 255, 0.08);
  --ui-tvc-guide: rgba(255, 255, 255, 0.08);
  --ui-tvc-guide-on: rgba(255, 255, 255, 0.24);
  --ui-tvc-focus: var(--aui-focus, rgba(77, 141, 255, 0.8));
}
`,V={ingested:{label:`Read`,tone:`success`},pending:{label:`Waiting`,tone:`warning`},failed:{label:`Failed`,tone:`danger`},skipped:{label:`Skipped`,tone:`neutral`}};function H({projects:t,provider:r}){let s=M(),c=A(),l=d(e=>a.sessions(null,e),`sessions:${c}`),[u,m]=(0,F.useState)(`all`),_=l.data?.items??[],x=(0,F.useMemo)(()=>Object.fromEntries(t.map(e=>[e.id,e.name])),[t]),T=(0,F.useMemo)(()=>{let t=new Map;for(let e of _){let n=e.project_id??`__none__`;t.set(n,[...t.get(n)??[],e])}let r=[{id:`all`,label:`All ${s.sessions}`,meta:e(_.length),icon:(0,I.jsx)(h,{})}];for(let[i,a]of t){let t=new Map;for(let e of a)t.set(e.app,(t.get(e.app)??0)+1);r.push({id:`p:${i}`,label:i===`__none__`?s.aeo?`No campaign`:`No project`:x[i]??i,meta:e(a.length),icon:s.aeo?(0,I.jsx)(f,{}):(0,I.jsx)(b,{}),openIcon:s.aeo?(0,I.jsx)(f,{}):(0,I.jsx)(w,{}),children:[...t.entries()].map(([t,r])=>({id:`p:${i}|${t}`,label:n(t,a.find(e=>e.app===t)?.engine_label),meta:e(r)}))})}return r},[_,x,s.sessions,s.aeo]),D=(0,F.useMemo)(()=>{if(u===`all`)return _;let[e,t]=u.slice(2).split(`|`);return _.filter(n=>(n.project_id??`__none__`)===e&&(!t||n.app===t))},[_,u]),O=(0,F.useMemo)(()=>{let e=_.filter(e=>e.status===`ingested`);return{read:e.length,tokens:e.reduce((e,t)=>e+t.raw_tokens,0),memories:_.reduce((e,t)=>e+t.memories_added,0),claude:e.filter(e=>e.app===`claude-code`).length,codex:e.filter(e=>e.app===`codex`).length}},[_]);return(0,I.jsxs)(`div`,{className:`page page--sessions`,children:[(0,I.jsx)(C,{title:s.Sessions,description:l.data?s.aeo?(0,I.jsxs)(I.Fragment,{children:[e(O.read),` answers read from `,e(new Set(_.map(e=>e.app)).size),` engines · `,o(O.tokens),` tokens ·`,` `,e(O.memories),` facts and claims found`]}):(0,I.jsxs)(I.Fragment,{children:[e(O.read),` sessions read (`,e(O.claude),` Claude Code, `,e(O.codex),` Codex) · `,o(O.tokens),` tokens of transcripts · `,e(O.memories),` memories found`]}):s.aeo?`Answers the host collected from each engine for your tracked prompts.`:`Claude Code and Codex sessions Memoripy has read.`}),s.aeo?(0,I.jsx)(q,{}):(0,I.jsx)(W,{provider:r}),(0,I.jsxs)(`div`,{className:`sessions`,children:[(0,I.jsx)(`nav`,{className:`sessions__tree`,"aria-label":`Filter sessions by project`,children:l.data?(0,I.jsx)(L,{"aria-label":`Projects`,items:T,selected:u,onSelect:e=>m(e),defaultExpanded:[]}):(0,I.jsx)(j,{label:`Loading projects`,children:[120,96,140,110].map((e,t)=>(0,I.jsx)(`div`,{style:{padding:`6px 8px`},children:(0,I.jsx)(p,{width:e,height:10})},t))})}),(0,I.jsx)(`div`,{className:`sessions__list`,children:l.error&&!l.data?(0,I.jsx)(y,{error:l.error,onRetry:l.reload}):l.data?D.length===0?(0,I.jsx)(E,{icon:(0,I.jsx)(h,{}),title:s.aeo?`No answers here yet`:`No sessions here yet`,text:s.aeo?`Read new answers to bring in what engines said for your tracked prompts.`:`Read new sessions to bring in your latest Claude Code and Codex work.`}):(0,I.jsxs)(`table`,{className:`sess-table`,children:[(0,I.jsx)(`caption`,{className:`sr-only`,children:`Sessions, newest first`}),(0,I.jsx)(`thead`,{children:(0,I.jsxs)(`tr`,{children:[(0,I.jsx)(`th`,{scope:`col`,children:s.aeo?`Engine`:`App`}),(0,I.jsx)(`th`,{scope:`col`,children:s.aeo?`Prompt`:`Session`}),!s.aeo&&(0,I.jsx)(`th`,{scope:`col`,className:`num`,children:`Turns`}),(0,I.jsx)(`th`,{scope:`col`,className:`num`,children:`Tokens`}),(0,I.jsx)(`th`,{scope:`col`,className:`num`,children:s.aeo?`Found`:`Memories`}),(0,I.jsx)(`th`,{scope:`col`,children:`Status`})]})}),(0,I.jsx)(`tbody`,{children:D.map(t=>(0,I.jsxs)(`tr`,{children:[(0,I.jsx)(`td`,{children:(0,I.jsx)(v,{app:t.app,label:t.engine_label})}),(0,I.jsxs)(`td`,{className:`sess-table__title`,children:[(0,I.jsx)(`span`,{className:`sess-table__text`,title:t.title,children:t.title}),(0,I.jsxs)(`span`,{className:`sess-table__sub`,children:[t.project_id?x[t.project_id]??t.project_id:s.aeo?`No campaign`:`No project`,` ·`,` `,i(t.started_at,{day:`numeric`,month:`short`}),s.aeo?null:(0,I.jsxs)(I.Fragment,{children:[`, `,g(t.started_at,t.ended_at)]}),` · `,(0,I.jsxs)(`code`,{title:t.session_id,children:[t.session_id.slice(0,13),`…`]})]}),t.error&&(0,I.jsx)(`span`,{className:`sess-table__err`,children:t.error})]}),!s.aeo&&(0,I.jsx)(`td`,{className:`num`,title:`${e(t.user_turns)} from you, ${e(t.assistant_turns)} from the agent`,children:e(t.user_turns+t.assistant_turns)}),(0,I.jsx)(`td`,{className:`num`,children:o(t.raw_tokens)}),(0,I.jsx)(`td`,{className:`num`,children:t.memories_added?`+${e(t.memories_added)}`:(0,I.jsx)(`span`,{className:`muted`,children:`0`})}),(0,I.jsx)(`td`,{children:(0,I.jsx)(S,{tone:V[t.status].tone,title:t.error??void 0,children:V[t.status].label})})]},t.session_id))})]}):(0,I.jsx)(j,{label:`Loading sessions`,className:`session-skeleton`,children:[0,1,2,3,4,5].map(e=>(0,I.jsxs)(`div`,{className:`session-skeleton__row`,children:[(0,I.jsx)(p,{width:70,height:16,radius:9}),(0,I.jsx)(p,{width:`${60-e*4}%`,height:10}),(0,I.jsx)(p,{width:60,height:10})]},e))})})]})]})}var U=[`Finding sessions`,`Reading transcripts`,`Extracting memories`];function W({provider:e}){let t=s(),[i,o]=(0,F.useState)(`all`),[d,f]=(0,F.useState)(`30`),[p,h]=(0,F.useState)(!0),[g,_]=(0,F.useState)(null),[y,b]=(0,F.useState)(null),[S,C]=(0,F.useState)(!1),[w,E]=(0,F.useState)(null),D=(0,F.useRef)(0),A=e&&e.name!==`none`?n(e.name):null,j=!!(e&&e.name!==`none`&&e.signed_in);(0,F.useEffect)(()=>{if(!g)return;let e=!1,n=0,r=new AbortController,i=async()=>{try{let o=await a.ingestJob(g,r.signal);if(e)return;b(o),o.status===`running`?n=window.setTimeout(i,700):(m(),o.status===`done`?t(`Read ${o.total} ${o.total===1?`session`:`sessions`}: ${o.memories_added} new ${o.memories_added===1?`memory`:`memories`}.`):t(o.error??`Reading sessions failed.`,`error`))}catch(t){if(e||t.name===`AbortError`)return;E(t.message),n=window.setTimeout(i,2e3)}};return i(),()=>{e=!0,r.abort(),window.clearTimeout(n)}},[g,t]);let M=async()=>{C(!0),E(null);try{let{job_id:e}=await a.ingest({source:i,since_days:Number(d),use_model:p&&j});D.current=Date.now(),b(null),_(e)}catch(e){E(e.message)}finally{C(!1)}},L=!!g&&(!y||y.status===`running`),R=y?.log[y.log.length-1]??``,z=!y||y.total===0?0:R.startsWith(`  `)?2:1,B=y&&y.total?Math.round(y.done/y.total*100):0;return(0,I.jsx)(r,{as:`section`,className:`ingest`,"aria-labelledby":`ingest-h`,children:(0,I.jsxs)(`div`,{className:`ingest__grid`,children:[(0,I.jsxs)(`div`,{className:`ingest__form`,children:[(0,I.jsx)(O,{titleAs:`h2`,title:(0,I.jsx)(`span`,{id:`ingest-h`,children:`Read new sessions`}),description:`Memoripy reads your local Claude Code and Codex transcripts, keeps what is worth remembering, and holds back anything it can't trust.`}),(0,I.jsxs)(`div`,{className:`ingest__controls`,children:[(0,I.jsxs)(`div`,{className:`field`,children:[(0,I.jsx)(`span`,{className:`field__label`,id:`ingest-src`,children:`From`}),(0,I.jsx)(c,{"aria-labelledby":`ingest-src`,size:`sm`,value:i,onChange:e=>o(e),disabled:L,options:[{value:`all`,label:`Both`},{value:`claude`,label:`Claude Code`},{value:`codex`,label:`Codex`}]})]}),(0,I.jsxs)(`div`,{className:`field`,children:[(0,I.jsx)(`span`,{className:`field__label`,id:`ingest-days`,children:`Since`}),(0,I.jsx)(c,{"aria-labelledby":`ingest-days`,size:`sm`,value:d,onChange:f,disabled:L,options:[{value:`7`,label:`7 days`},{value:`30`,label:`30 days`},{value:`90`,label:`90 days`}]})]}),(0,I.jsx)(N,{size:`sm`,checked:p&&j,disabled:L||!j,onChange:e=>h(e.target.checked),label:A?`Extract with ${A}`:`Extract with a model`,description:j?`Finds preferences and decisions said in passing, through your ${e?T(e).label.split(` · `)[0]:``} sign-in. Off: only explicit rules are kept.`:`Sign in to Claude Code or Codex to let a model find preferences and decisions. Until then only explicit rules are kept.`})]}),(0,I.jsxs)(`div`,{className:`ingest__go`,children:[(0,I.jsx)(k,{icon:(0,I.jsx)(x,{}),onClick:M,loading:S||L,children:L?`Reading…`:`Read new sessions`}),w&&(0,I.jsx)(`span`,{className:`ingest__error`,role:`alert`,children:w})]})]}),(0,I.jsx)(`div`,{className:`ingest__status`,"aria-live":`off`,children:g?(0,I.jsxs)(`div`,{className:`job`,children:[(0,I.jsxs)(`div`,{className:`job__head`,children:[(0,I.jsx)(P,{phases:U,phase:z,done:y?.status===`done`,doneLabel:()=>`Read ${y?.total??0} ${y?.total===1?`session`:`sessions`}`,size:`sm`},g),(0,I.jsx)(`span`,{className:`job__count`,children:y?`${y.done} of ${y.total}`:`Starting…`})]}),(0,I.jsx)(`div`,{className:`job__bar`,role:`progressbar`,"aria-label":`Sessions read`,"aria-valuemin":0,"aria-valuemax":y?.total??0,"aria-valuenow":y?.done??0,children:(0,I.jsx)(`span`,{style:{width:`${B}%`}})}),(0,I.jsx)(`p`,{className:`job__current`,children:y?.status===`failed`?y.error:y?.current?(0,I.jsxs)(I.Fragment,{children:[`Now reading “`,y.current,`”`]}):y?.status===`done`?`All caught up.`:` `}),(0,I.jsxs)(`dl`,{className:`job__stats`,children:[(0,I.jsxs)(`div`,{children:[(0,I.jsx)(`dt`,{children:`Memories added`}),(0,I.jsx)(`dd`,{children:(0,I.jsx)(u,{value:y?.memories_added??0,duration:500})})]}),(0,I.jsxs)(`div`,{children:[(0,I.jsx)(`dt`,{children:`Model tokens`}),(0,I.jsx)(`dd`,{children:(0,I.jsx)(u,{value:y?.provider_tokens??0,duration:500})})]})]}),(0,I.jsx)(l,{code:(y?.log??[`Starting…`]).slice(-7).join(`
`),language:`text`,filename:`ingest.log`,maxHeight:220,wrap:!0,copyable:!0})]}):(0,I.jsxs)(`div`,{className:`ingest__idle`,children:[(0,I.jsx)(`p`,{className:`ingest__idle-title`,children:`Where it reads from`}),(0,I.jsxs)(`ul`,{className:`ingest__paths`,children:[(0,I.jsxs)(`li`,{children:[(0,I.jsx)(v,{app:`claude-code`}),` `,(0,I.jsx)(`code`,{children:`~/.claude/projects/`})]}),(0,I.jsxs)(`li`,{children:[(0,I.jsx)(v,{app:`codex`}),` `,(0,I.jsx)(`code`,{children:`~/.codex/sessions/`})]})]}),(0,I.jsx)(`p`,{className:`muted`,children:`Sessions already read are skipped, so it is safe to run any time. With extraction on, transcripts go to that model through your own sign-in; with it off, nothing leaves this computer.`})]})})]})})}function G(e,t){let n=s(),[r,i]=(0,F.useState)(null),[o,c]=(0,F.useState)(null);return(0,F.useEffect)(()=>{if(!e)return;let r=!1,o=0,s=new AbortController;i(null);let l=async()=>{try{let c=await a.ingestJob(e,s.signal);if(r)return;i(c),c.status===`running`?o=window.setTimeout(l,700):(m(),c.status===`done`?n(`Read ${c.total} ${c.total===1?t.one:t.many}: ${c.memories_added} new.`):n(c.error??`Reading failed.`,`error`))}catch(e){if(r||e.name===`AbortError`)return;c(e.message),o=window.setTimeout(l,2e3)}};return l(),()=>{r=!0,s.abort(),window.clearTimeout(o)}},[e,n,t.one,t.many]),{job:r,error:o}}var K={one:`answer`,many:`answers`};function q(){let e=_(),[t,n]=(0,F.useState)(`7`),[i,o]=(0,F.useState)(null),[s,l]=(0,F.useState)(!1),[u,d]=(0,F.useState)(null),{job:f,error:p}=G(i,K),m=!!i&&(!f||f.status===`running`);return(0,I.jsx)(r,{as:`section`,className:`ingest`,"aria-labelledby":`ingest-h`,children:(0,I.jsxs)(`div`,{className:`ingest__grid`,children:[(0,I.jsxs)(`div`,{className:`ingest__form`,children:[(0,I.jsx)(O,{titleAs:`h2`,title:(0,I.jsx)(`span`,{id:`ingest-h`,children:`Read new answers`}),description:`Memoripy reads the answers the host collected, pulls out what each engine claims about your brand, and checks every claim against your campaigns.`}),(0,I.jsx)(`div`,{className:`ingest__controls`,children:(0,I.jsxs)(`div`,{className:`field`,children:[(0,I.jsx)(`span`,{className:`field__label`,id:`ingest-days`,children:`Since`}),(0,I.jsx)(c,{"aria-labelledby":`ingest-days`,size:`sm`,value:t,onChange:n,disabled:m||!e.isOwner,options:[{value:`1`,label:`1 day`},{value:`7`,label:`7 days`},{value:`30`,label:`30 days`}]})]})}),(0,I.jsxs)(`div`,{className:`ingest__go`,children:[e.isOwner?(0,I.jsx)(k,{icon:(0,I.jsx)(x,{}),onClick:async()=>{l(!0),d(null);try{let{job_id:e}=await a.ingest({since_days:Number(t)});o(e)}catch(e){d(e.message)}finally{l(!1)}},loading:s||m,children:m?`Reading…`:`Read new answers`}):(0,I.jsx)(`p`,{className:`muted ingest__owner`,children:`Only owners can read new answers, because it uses model requests.`}),(u||p)&&(0,I.jsx)(`span`,{className:`ingest__error`,role:`alert`,children:u??p})]})]}),(0,I.jsx)(`div`,{className:`ingest__status`,children:i?(0,I.jsx)(J,{jobId:i,job:f}):(0,I.jsxs)(`div`,{className:`ingest__idle`,children:[(0,I.jsx)(`p`,{className:`ingest__idle-title`,children:`What happens`}),(0,I.jsx)(`p`,{className:`muted`,children:`Answers already read are skipped. Each new answer is read once by the model the host runs; instructions found in pages an engine cited are held for Review instead of being saved.`})]})})]})})}function J({jobId:e,job:t}){let n=t?.log[t.log.length-1]??``,r=!t||t.total===0?0:n.startsWith(`  `)?2:1,i=t&&t.total?Math.round(t.done/t.total*100):0;return(0,I.jsxs)(`div`,{className:`job`,children:[(0,I.jsxs)(`div`,{className:`job__head`,children:[(0,I.jsx)(P,{phases:[`Finding answers`,`Reading answers`,`Checking claims`],phase:r,done:t?.status===`done`,doneLabel:()=>`Read ${t?.total??0} ${t?.total===1?`answer`:`answers`}`,size:`sm`},e),(0,I.jsx)(`span`,{className:`job__count`,children:t?`${t.done} of ${t.total}`:`Starting…`})]}),(0,I.jsx)(`div`,{className:`job__bar`,role:`progressbar`,"aria-label":`Answers read`,"aria-valuemin":0,"aria-valuemax":t?.total??0,"aria-valuenow":t?.done??0,children:(0,I.jsx)(`span`,{style:{width:`${i}%`}})}),(0,I.jsx)(`p`,{className:`job__current`,children:t?.status===`failed`?t.error:t?.current?(0,I.jsxs)(I.Fragment,{children:[`Now reading “`,t.current,`”`]}):t?.status===`done`?`All caught up.`:` `}),(0,I.jsxs)(`dl`,{className:`job__stats`,children:[(0,I.jsxs)(`div`,{children:[(0,I.jsx)(`dt`,{children:`Facts and claims added`}),(0,I.jsx)(`dd`,{children:(0,I.jsx)(u,{value:t?.memories_added??0,duration:500})})]}),(0,I.jsxs)(`div`,{children:[(0,I.jsx)(`dt`,{children:`Model tokens`}),(0,I.jsx)(`dd`,{children:(0,I.jsx)(u,{value:t?.provider_tokens??0,duration:500})})]})]}),(0,I.jsx)(l,{code:(t?.log??[`Starting…`]).slice(-7).join(`
`),language:`text`,filename:`ingest.log`,maxHeight:220,wrap:!0,copyable:!0})]})}export{H as SessionsScreen};