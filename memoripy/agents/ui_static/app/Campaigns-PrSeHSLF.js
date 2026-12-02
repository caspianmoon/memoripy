import{$ as e,A as t,At as n,C as r,D as i,Dt as a,Et as o,G as s,J as c,St as l,T as u,Tt as d,Z as f,_t as p,b as m,bt as h,h as g,it as _,kt as v,lt as y,n as b,q as x,r as S,st as C,ut as w,v as T,vt as E,w as D,wt as O,x as k,y as A,yt as j}from"./index-BZe8F3Jc.js";import{n as M,t as N}from"./dialog-clean-BuJDYNkG.js";import{t as P}from"./text-field-clean-jAjTv1VK.js";var F=n(),I=E();function L({label:e,hint:t,error:n,optional:r=!1,counter:i=!1,minRows:a=3,maxRows:o=10,expandable:s=!1,expandedRows:c=16,expanded:l,onExpandedChange:u,onSubmitShortcut:d,className:f,inputClassName:p,id:m,value:h,defaultValue:g,onChange:_,onKeyDown:v,disabled:y,readOnly:b,maxLength:x,ref:S,"aria-describedby":C,...w}){let T=(0,F.useId)(),E=m??`${T}-input`,D=`${T}-message`,O=`${T}-count`,k=(0,F.useRef)(null),[A,j]=(0,F.useState)(String(g??``)),M=h==null?A:String(h),[N,P]=(0,F.useState)(!1),L=s&&(l??N),[H,U]=(0,F.useState)(!1),W=(0,F.useRef)(0);(0,F.useEffect)(()=>()=>window.clearTimeout(W.current),[]);let G=!!n||w[`aria-invalid`]===!0||w[`aria-invalid`]===`true`,K=R(n)?n:R(t)?t:null,q=i&&typeof x==`number`,J=e==null&&!w[`aria-label`]&&!w[`aria-labelledby`]&&typeof w.placeholder==`string`?w.placeholder:void 0,Y=()=>{let e=k.current;if(!e)return;let t=getComputedStyle(e),n=parseFloat(t.lineHeight)||20,r=parseFloat(t.paddingTop)+parseFloat(t.paddingBottom),i=(L?Math.max(c,a):a)*n+r,s=(L?Math.max(c,o):Math.max(o,a))*n+r,l=e.style.height;e.style.height=`auto`;let u=e.scrollHeight,d=Math.min(Math.max(u,i),s);e.style.height=l,e.offsetHeight,e.style.height=`${d}px`,e.style.overflowY=u>s+1?`auto`:`hidden`};(0,F.useLayoutEffect)(Y,[M,L,a,o,c]),(0,F.useEffect)(()=>{let e=k.current;if(!e||typeof ResizeObserver>`u`)return;let t=e.clientWidth,n=new ResizeObserver(()=>{e.clientWidth!==t&&(t=e.clientWidth,Y())}),r=window.matchMedia(`(pointer: coarse)`);return r.addEventListener(`change`,Y),n.observe(e),()=>{n.disconnect(),r.removeEventListener(`change`,Y)}}),(0,F.useEffect)(()=>{let e=k.current?.form;if(!e||h!==void 0)return;let t=()=>window.setTimeout(()=>j(k.current?.value??``));return e.addEventListener(`reset`,t),()=>e.removeEventListener(`reset`,t)},[h]);let X=()=>{let e=!L;U(!0),window.clearTimeout(W.current),W.current=window.setTimeout(()=>U(!1),320),l===void 0&&P(e),u?.(e)};return(0,I.jsxs)(`div`,{className:[`ui-tac`,f].filter(Boolean).join(` `),"data-invalid":G||void 0,"data-disabled":y||void 0,"data-readonly":b||void 0,"data-expandable":s||void 0,children:[(0,I.jsx)(`style`,{href:`ui-text-area-clean`,precedence:`default`,children:V}),e!=null&&(0,I.jsxs)(`div`,{className:`ui-tac__head`,children:[(0,I.jsx)(`label`,{className:`ui-tac__label`,htmlFor:E,children:e}),r&&(0,I.jsx)(`span`,{className:`ui-tac__optional`,children:`Optional`})]}),(0,I.jsxs)(`div`,{className:`ui-tac__box`,children:[(0,I.jsx)(`textarea`,{...w,ref:e=>{k.current=e,typeof S==`function`?S(e):S&&(S.current=e)},id:E,className:[`ui-tac__input`,p].filter(Boolean).join(` `),rows:a,value:h,defaultValue:g,disabled:y,readOnly:b,maxLength:x,dir:w.dir??`auto`,"aria-label":w[`aria-label`]??J,"aria-invalid":G||void 0,"aria-describedby":[C,K?D:null,q?O:null].filter(Boolean).join(` `)||void 0,"aria-keyshortcuts":d?`Meta+Enter Control+Enter`:w[`aria-keyshortcuts`],"data-gliding":H||void 0,onChange:e=>{h===void 0&&j(e.target.value),_?.(e)},onKeyDown:e=>{d&&e.key===`Enter`&&(e.metaKey||e.ctrlKey)&&!e.nativeEvent.isComposing&&(e.preventDefault(),d(e.currentTarget.value)),v?.(e)}}),s&&!y&&(0,I.jsx)(`button`,{type:`button`,className:`ui-tac__expand`,"aria-label":L?`Less room`:`More room`,"aria-pressed":L,"aria-controls":E,onClick:X,children:(0,I.jsx)(`span`,{className:`ui-tac__swap`,children:L?(0,I.jsx)(B,{}):(0,I.jsx)(z,{})},L?`less`:`more`)})]}),(K||q)&&(0,I.jsxs)(`div`,{className:`ui-tac__foot`,children:[(0,I.jsx)(`p`,{className:`ui-tac__message`,id:D,dir:`auto`,"aria-live":R(n)?`polite`:void 0,children:K},R(n)?`error`:`hint`),q&&(0,I.jsxs)(`span`,{className:`ui-tac__count`,id:O,"data-full":M.length===x||void 0,"data-over":M.length>x||void 0,children:[M.length.toLocaleString(),`/`,x.toLocaleString()]})]})]})}var R=e=>e!=null&&typeof e!=`boolean`&&e!==``;function z(){return(0,I.jsx)(`svg`,{viewBox:`0 0 24 24`,width:`16`,height:`16`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.6`,strokeLinecap:`round`,strokeLinejoin:`round`,"aria-hidden":`true`,children:(0,I.jsx)(`path`,{d:`M16.5 3h4.5v4.5M21 3l-6 6M7.5 21H3v-4.5M3 21l6-6`})})}function B(){return(0,I.jsx)(`svg`,{viewBox:`0 0 24 24`,width:`16`,height:`16`,fill:`none`,stroke:`currentColor`,strokeWidth:`1.6`,strokeLinecap:`round`,strokeLinejoin:`round`,"aria-hidden":`true`,children:(0,I.jsx)(`path`,{d:`M14.5 5v4.5H19M14.5 9.5 20 4M9.5 19v-4.5H5M9.5 14.5 4 20`})})}var V=`
/* Colors and motion as variables – override them on .ui-tac (see Theming in the docs) */
.ui-tac {
  --ui-tac-title: var(--aui-ink, rgba(0, 0, 0, 0.88));
  --ui-tac-ink: var(--aui-ink, rgba(0, 0, 0, 0.88));
  --ui-tac-muted: var(--aui-muted, rgba(0, 0, 0, 0.61));
  --ui-tac-subtle: var(--aui-muted, rgba(0, 0, 0, 0.45));
  --ui-tac-faint: var(--aui-placeholder, rgba(0, 0, 0, 0.3));
  --ui-tac-icon: var(--aui-muted, rgba(0, 0, 0, 0.447));
  --ui-tac-surface: var(--aui-surface, #ffffff);
  --ui-tac-wash: rgba(0, 0, 0, 0.04);
  --ui-tac-readonly: rgba(0, 0, 0, 0.02);
  --ui-tac-shadow: 0 0 0 0.5px var(--aui-border, rgba(0, 0, 0, 0.08)), 0 1px 1px -1px rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.05);
  --ui-tac-shadow-hover: 0 0 0 0.5px var(--aui-border-strong, rgba(0, 0, 0, 0.13)), 0 1px 1px -1px rgba(0, 0, 0, 0.12), 0 1px 2px 0 rgba(0, 0, 0, 0.06);
  --ui-tac-shadow-focus: 0 0 0 1px var(--aui-border-strong, rgba(0, 0, 0, 0.28)), 0 1px 2px 0 rgba(0, 0, 0, 0.06);
  --ui-tac-danger: var(--aui-danger, #c4320a);
  --ui-tac-danger-edge: color-mix(in srgb, var(--aui-red, #f04438) 55%, transparent);
  --ui-tac-danger-edge-focus: rgba(229, 72, 77, 0.8);
  --ui-tac-focus: var(--aui-focus, rgba(0, 96, 226, 0.7));
  --ui-tac-ease: cubic-bezier(0.22, 1, 0.36, 1);

  --fs: 13px;
  --lh: 20px;

  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
  font-family: var(--aui-font, "Inter", "InterVariable", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif);
  font-size: 13px;
  line-height: 20px;
  color: var(--ui-tac-ink);
  -webkit-font-smoothing: antialiased;
}
/* Touch screens: 16px text, so iOS doesn't zoom in on focus */
@media (pointer: coarse) {
  .ui-tac { --fs: 16px; --lh: 24px; }
}

.ui-tac__head { display: flex; align-items: baseline; gap: 6px; min-width: 0; }
.ui-tac__label { min-width: 0; font-weight: 500; color: var(--ui-tac-title); overflow-wrap: anywhere; cursor: default; }
.ui-tac__optional { flex: none; font-size: 12px; line-height: 16px; color: var(--ui-tac-subtle); }

/* The box: white, a hairline shadow as its edge; hover and focus only make that edge firmer */
.ui-tac__box {
  position: relative;
  display: flex;
  min-width: 0;
  border-radius: var(--aui-radius, 8px);
  background: var(--ui-tac-surface);
  box-shadow: var(--ui-tac-shadow);
  cursor: text;
  transition: box-shadow 140ms ease, background-color 140ms ease;
}
.ui-tac__box:hover { box-shadow: var(--ui-tac-shadow-hover); }
.ui-tac__box:focus-within { box-shadow: var(--ui-tac-shadow-focus); }
.ui-tac[data-invalid] .ui-tac__box { box-shadow: 0 0 0 1px var(--ui-tac-danger-edge), 0 1px 2px 0 rgba(0, 0, 0, 0.05); animation: ui-tac-nudge 320ms var(--ui-tac-ease); }
.ui-tac[data-invalid] .ui-tac__box:focus-within { box-shadow: 0 0 0 1px var(--ui-tac-danger-edge-focus), 0 1px 2px 0 rgba(0, 0, 0, 0.05); }
.ui-tac[data-readonly] .ui-tac__box { background: var(--ui-tac-readonly); box-shadow: 0 0 0 0.5px rgba(0, 0, 0, 0.08); cursor: default; }
.ui-tac[data-disabled] .ui-tac__box { background: var(--ui-tac-readonly); box-shadow: 0 0 0 0.5px rgba(0, 0, 0, 0.06); cursor: not-allowed; }
.ui-tac[data-disabled] { opacity: 0.55; }

.ui-tac__input {
  display: block;
  flex: 1;
  box-sizing: border-box;
  width: 100%;
  min-width: 0;
  margin: 0;
  padding: 7px 10px;
  border: 0;
  border-radius: inherit;
  outline: 0;
  background: transparent;
  font: inherit;
  font-size: var(--fs);
  line-height: var(--lh);
  color: var(--ui-tac-ink);
  overflow-wrap: anywhere;
  resize: none;
  overflow-y: hidden;
  scrollbar-width: thin;
  -webkit-appearance: none;
  appearance: none;
}
/* The corner button keeps clear of the text */
.ui-tac[data-expandable] .ui-tac__input { padding-inline-end: 36px; }
.ui-tac__input::placeholder { color: var(--ui-tac-faint); opacity: 1; }
.ui-tac__input:disabled { cursor: not-allowed; }
.ui-tac__input[data-gliding] { transition: height 300ms var(--ui-tac-ease); }

/* More room: a small ghost button in the top corner */
.ui-tac__expand {
  position: absolute;
  top: 4px;
  inset-inline-end: 4px;
  display: grid;
  place-items: center;
  width: 26px;
  height: 26px;
  margin: 0;
  padding: 0;
  border: 0;
  border-radius: 5px;
  background: transparent;
  color: var(--ui-tac-icon);
  cursor: pointer;
  -webkit-tap-highlight-color: transparent;
  transition: background-color 140ms ease, color 140ms ease;
}
.ui-tac__expand:hover { background: var(--ui-tac-wash); color: var(--ui-tac-ink); }
.ui-tac__expand:focus-visible { outline: 2px solid var(--ui-tac-focus); outline-offset: -2px; }
.ui-tac__expand svg { display: block; }
.ui-tac__swap { display: grid; animation: ui-tac-swap 280ms var(--ui-tac-ease); }
@media (pointer: coarse) {
  .ui-tac__expand { width: 32px; height: 32px; }
  .ui-tac__expand::before { content: ""; position: absolute; inset: -4px; }
  .ui-tac[data-expandable] .ui-tac__input { padding-inline-end: 42px; }
}

/* Under the field: the hint, or the error in its place, and the count */
.ui-tac__foot { display: flex; align-items: flex-start; gap: 12px; min-width: 0; }
.ui-tac__message {
  flex: 1;
  min-width: 0;
  margin: 0;
  font-size: 12px;
  line-height: 16px;
  color: var(--ui-tac-subtle);
  overflow-wrap: anywhere;
  animation: ui-tac-message 260ms var(--ui-tac-ease);
}
.ui-tac[data-invalid] .ui-tac__message { color: var(--ui-tac-danger); }
.ui-tac__count { flex: none; margin-left: auto; font-size: 12px; line-height: 16px; font-variant-numeric: tabular-nums; color: var(--ui-tac-faint); transition: color 140ms ease; }
.ui-tac__count[data-full] { color: var(--ui-tac-muted); }
.ui-tac__count[data-over] { color: var(--ui-tac-danger); }

@keyframes ui-tac-nudge {
  30% { transform: translateX(-3px); }
  65% { transform: translateX(2px); }
}
@keyframes ui-tac-message {
  from { opacity: 0; transform: translateY(-3px); filter: blur(2px); }
}
@keyframes ui-tac-swap {
  from { opacity: 0; transform: scale(0.6); filter: blur(2px); }
}

@media (prefers-reduced-motion: reduce) {
  .ui-tac *, .ui-tac[data-invalid] .ui-tac__box { animation-duration: 1ms !important; }
  .ui-tac__box, .ui-tac__input[data-gliding] { transition-duration: 1ms; }
}

/* Dark mode: follows a .dark class or data-theme="dark" on any ancestor, e.g. <html> */
:where(.dark, [data-theme="dark"]) .ui-tac {
  --ui-tac-title: var(--aui-ink, rgba(255, 255, 255, 0.92));
  --ui-tac-ink: var(--aui-ink, rgba(255, 255, 255, 0.9));
  --ui-tac-muted: var(--aui-muted, rgba(255, 255, 255, 0.62));
  --ui-tac-subtle: var(--aui-muted, rgba(255, 255, 255, 0.46));
  --ui-tac-faint: var(--aui-placeholder, rgba(255, 255, 255, 0.3));
  --ui-tac-icon: var(--aui-muted, rgba(255, 255, 255, 0.5));
  --ui-tac-surface: var(--aui-surface, #1c1c1e);
  --ui-tac-wash: rgba(255, 255, 255, 0.07);
  --ui-tac-readonly: rgba(255, 255, 255, 0.03);
  --ui-tac-shadow: 0 0 0 0.5px var(--aui-border, rgba(255, 255, 255, 0.14)), 0 1px 2px 0 rgba(0, 0, 0, 0.4);
  --ui-tac-shadow-hover: 0 0 0 0.5px var(--aui-border-strong, rgba(255, 255, 255, 0.2)), 0 1px 2px 0 rgba(0, 0, 0, 0.4);
  --ui-tac-shadow-focus: 0 0 0 1px var(--aui-border-strong, rgba(255, 255, 255, 0.3)), 0 1px 2px 0 rgba(0, 0, 0, 0.4);
  --ui-tac-danger: var(--aui-danger, #ff8a7a);
  --ui-tac-danger-edge: color-mix(in srgb, var(--aui-red, #ff6b5f) 50%, transparent);
  --ui-tac-danger-edge-focus: rgba(255, 99, 105, 0.75);
  --ui-tac-focus: var(--aui-focus, rgba(77, 141, 255, 0.8));
}
:where(.dark, [data-theme="dark"]) .ui-tac[data-readonly] .ui-tac__box,
:where(.dark, [data-theme="dark"]) .ui-tac[data-disabled] .ui-tac__box { box-shadow: 0 0 0 0.5px rgba(255, 255, 255, 0.12); }
`;function H({label:e,description:t,indeterminate:n=!1,error:r,variant:i=`plain`,className:a,id:o,disabled:s,ref:c,"aria-describedby":l,...u}){let d=(0,F.useId)(),f=o??`${d}-input`,p=`${d}-desc`,m=`${d}-error`,h=(0,F.useRef)(null),g=r!=null&&typeof r!=`boolean`&&r!==``;return(0,F.useEffect)(()=>{h.current&&(h.current.indeterminate=n)},[n]),(0,I.jsxs)(`div`,{className:[`ui-chkc`,a].filter(Boolean).join(` `),"data-variant":i===`card`?`card`:`plain`,"data-invalid":r?!0:void 0,"data-disabled":s||void 0,children:[(0,I.jsx)(`style`,{href:`ui-checkbox-clean`,precedence:`default`,children:U}),(0,I.jsxs)(`label`,{className:`ui-chkc__row`,htmlFor:f,children:[(0,I.jsxs)(`span`,{className:`ui-chkc__control`,children:[(0,I.jsx)(`input`,{...u,ref:e=>{h.current=e,e&&(e.indeterminate=n),typeof c==`function`?c(e):c&&(c.current=e)},id:f,type:`checkbox`,className:`ui-chkc__input`,disabled:s,"aria-invalid":r?!0:void 0,"aria-describedby":[l,t?p:null,g?m:null].filter(Boolean).join(` `)||void 0,"data-indeterminate":n||void 0}),(0,I.jsx)(`span`,{className:`ui-chkc__box`,"aria-hidden":`true`,children:(0,I.jsxs)(`svg`,{className:`ui-chkc__mark`,viewBox:`0 0 16 16`,width:`16`,height:`16`,children:[(0,I.jsx)(`path`,{className:`ui-chkc__tick`,d:`M4 8.5 6.75 11.25 12 5`,pathLength:1}),(0,I.jsx)(`path`,{className:`ui-chkc__dash`,d:`M4.5 8h7`,pathLength:1})]})})]}),(e!=null||t!=null)&&(0,I.jsxs)(`span`,{className:`ui-chkc__text`,children:[e!=null&&(0,I.jsx)(`span`,{className:`ui-chkc__label`,children:e}),t!=null&&(0,I.jsx)(`span`,{className:`ui-chkc__desc`,id:p,children:t})]})]}),g&&(0,I.jsx)(`p`,{className:`ui-chkc__error`,id:m,"aria-live":`polite`,children:r})]})}var U=`
/* Colors and motion as variables – override them on .ui-chkc (see Theming in the docs) */
.ui-chkc {
  --ui-chkc-ink: var(--aui-ink, rgba(0, 0, 0, 0.88));
  --ui-chkc-subtle: var(--aui-muted, rgba(0, 0, 0, 0.45));
  --ui-chkc-surface: var(--aui-surface, #ffffff);
  --ui-chkc-edge: var(--aui-border-strong, rgba(0, 0, 0, 0.18));
  --ui-chkc-edge-hover: rgba(0, 0, 0, 0.32);
  --ui-chkc-fill: var(--aui-primary, rgba(0, 0, 0, 0.88));
  --ui-chkc-on-fill: var(--aui-on-primary, #ffffff);
  --ui-chkc-card-shadow: 0 0 0 0.5px var(--aui-border, rgba(0, 0, 0, 0.08)), 0 1px 1px -1px rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.05);
  --ui-chkc-card-shadow-hover: 0 0 0 0.5px rgba(0, 0, 0, 0.08), 0 4px 12px -6px rgba(0, 0, 0, 0.09), 0 1px 2px 0 rgba(0, 0, 0, 0.05);
  --ui-chkc-card-shadow-on: 0 0 0 0.5px rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.05);
  --ui-chkc-card-wash: rgba(0, 0, 0, 0.025);
  --ui-chkc-danger: var(--aui-danger, #c4320a);
  --ui-chkc-focus: var(--aui-focus, rgba(0, 96, 226, 0.7));
  --ui-chkc-ease: cubic-bezier(0.22, 1, 0.36, 1);

  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
  font-family: var(--aui-font, "Inter", "InterVariable", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif);
  font-size: 13px;
  line-height: 20px;
  color: var(--ui-chkc-ink);
  -webkit-font-smoothing: antialiased;
}

.ui-chkc__row { display: flex; align-items: flex-start; gap: 10px; min-width: 0; cursor: pointer; -webkit-tap-highlight-color: transparent; }
.ui-chkc[data-disabled] .ui-chkc__row { cursor: not-allowed; opacity: 0.5; }

/* The box sits on the first line of the label, centered on it */
.ui-chkc__control { position: relative; display: grid; flex: none; place-items: center; width: 16px; height: 20px; }
/* The real input covers the box (and a bit more, for touch) – invisible, but it takes the clicks and the focus */
.ui-chkc__input { position: absolute; inset: -6px; width: calc(100% + 12px); height: calc(100% + 12px); margin: 0; opacity: 0; cursor: inherit; }
.ui-chkc__box {
  display: grid;
  place-items: center;
  width: 16px;
  height: 16px;
  box-sizing: border-box;
  border-radius: 4.5px;
  background: var(--ui-chkc-surface);
  box-shadow: inset 0 0 0 1px var(--ui-chkc-edge), 0 1px 1px rgba(0, 0, 0, 0.04);
  color: var(--ui-chkc-on-fill);
  pointer-events: none;
  transition: background-color 160ms ease, box-shadow 160ms ease, transform 160ms var(--ui-chkc-ease);
}
.ui-chkc__row:hover .ui-chkc__input:not(:checked):not(:indeterminate):not(:disabled) + .ui-chkc__box { box-shadow: inset 0 0 0 1px var(--ui-chkc-edge-hover), 0 1px 1px rgba(0, 0, 0, 0.04); }
.ui-chkc__input:active:not(:disabled) + .ui-chkc__box { transform: scale(0.9); }
.ui-chkc__input:is(:checked, :indeterminate) + .ui-chkc__box { background: var(--ui-chkc-fill); box-shadow: none; }
.ui-chkc__input:focus-visible + .ui-chkc__box { outline: 2px solid var(--ui-chkc-focus); outline-offset: 2px; }
.ui-chkc[data-invalid] .ui-chkc__input:not(:checked) + .ui-chkc__box { box-shadow: inset 0 0 0 1px var(--ui-chkc-danger); }

/* The check draws itself; the dash grows from the middle */
.ui-chkc__mark { display: block; width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.ui-chkc__tick, .ui-chkc__dash { stroke-dasharray: 1; stroke-dashoffset: 1; }
.ui-chkc__input:checked:not(:indeterminate) + .ui-chkc__box .ui-chkc__tick { stroke-dashoffset: 0; transition: stroke-dashoffset 260ms 40ms var(--ui-chkc-ease); }
.ui-chkc__input:indeterminate + .ui-chkc__box .ui-chkc__dash { stroke-dashoffset: 0; transition: stroke-dashoffset 200ms var(--ui-chkc-ease); }

.ui-chkc__text { display: grid; min-width: 0; }
.ui-chkc__label { color: var(--ui-chkc-ink); overflow-wrap: anywhere; }
.ui-chkc__desc { font-size: 12px; line-height: 16px; color: var(--ui-chkc-subtle); overflow-wrap: anywhere; }
.ui-chkc__error { margin: 0 0 0 26px; font-size: 12px; line-height: 16px; color: var(--ui-chkc-danger); overflow-wrap: anywhere; animation: ui-chkc-message 260ms var(--ui-chkc-ease); }

/* Card: a bordered row, clickable as a whole – a soft shadow on hover; checked, it takes a faint gray fill (no dark edge) */
.ui-chkc[data-variant="card"] .ui-chkc__row {
  padding: 10px 12px;
  border-radius: 8px;
  background: var(--ui-chkc-surface);
  box-shadow: var(--ui-chkc-card-shadow);
  transition: box-shadow 200ms ease, background-color 200ms ease;
}
.ui-chkc[data-variant="card"]:not([data-disabled]) .ui-chkc__row:hover { box-shadow: var(--ui-chkc-card-shadow-hover); }
.ui-chkc[data-variant="card"] .ui-chkc__row:has(.ui-chkc__input:checked) { background: var(--ui-chkc-card-wash); box-shadow: var(--ui-chkc-card-shadow-on); }
.ui-chkc[data-variant="card"]:not([data-disabled]) .ui-chkc__row:has(.ui-chkc__input:checked):hover { box-shadow: var(--ui-chkc-card-shadow-hover); }
.ui-chkc[data-variant="card"] .ui-chkc__label { font-weight: 500; }
.ui-chkc[data-variant="card"] .ui-chkc__error { margin-left: 2px; }

/* Touch screens: 16px text and a bigger box */
@media (pointer: coarse) {
  .ui-chkc { font-size: 15px; line-height: 22px; }
  .ui-chkc__control { width: 20px; height: 22px; }
  .ui-chkc__box { width: 20px; height: 20px; border-radius: 5.5px; }
  .ui-chkc__mark { width: 18px; height: 18px; }
}

@keyframes ui-chkc-message {
  from { opacity: 0; transform: translateY(-3px); filter: blur(2px); }
}

@media (prefers-reduced-motion: reduce) {
  .ui-chkc *, .ui-chkc__row { transition-duration: 1ms !important; animation-duration: 1ms !important; }
}

/* Dark mode: follows a .dark class or data-theme="dark" on any ancestor, e.g. <html> */
:where(.dark, [data-theme="dark"]) .ui-chkc {
  --ui-chkc-ink: var(--aui-ink, rgba(255, 255, 255, 0.9));
  --ui-chkc-subtle: var(--aui-muted, rgba(255, 255, 255, 0.46));
  --ui-chkc-surface: var(--aui-surface, #1c1c1e);
  --ui-chkc-edge: var(--aui-border-strong, rgba(255, 255, 255, 0.22));
  --ui-chkc-edge-hover: rgba(255, 255, 255, 0.36);
  --ui-chkc-fill: var(--aui-primary, rgba(255, 255, 255, 0.9));
  --ui-chkc-on-fill: var(--aui-on-primary, #161618);
  --ui-chkc-card-shadow: 0 0 0 0.5px var(--aui-border, rgba(255, 255, 255, 0.14)), 0 1px 2px 0 rgba(0, 0, 0, 0.4);
  --ui-chkc-card-shadow-hover: 0 0 0 0.5px rgba(255, 255, 255, 0.16), 0 6px 14px -6px rgba(0, 0, 0, 0.45);
  --ui-chkc-card-shadow-on: 0 0 0 0.5px rgba(255, 255, 255, 0.18), 0 1px 2px 0 rgba(0, 0, 0, 0.4);
  --ui-chkc-card-wash: rgba(255, 255, 255, 0.045);
  --ui-chkc-danger: var(--aui-danger, #ff8a7a);
  --ui-chkc-focus: var(--aui-focus, rgba(77, 141, 255, 0.8));
}
`,W=12,G=50,K=600,q=120,J={active:`success`,paused:`warning`,draft:`neutral`},Y={active:`Active`,paused:`Paused`,draft:`Draft`};function X(){let e=v(),t=j(),n=d(),[i,o]=(0,F.useState)(0),s=l(e=>a.campaigns(e),`campaigns:${i}`),[c,p]=(0,F.useState)(null),[g,_]=(0,F.useState)(n.params.get(`new`)===`1`&&e.canEdit?`new`:null),y=()=>o(e=>e+1),C=s.data?.campaigns??[],E=C.find(e=>e.id===c)??C[0]??null;return(0,I.jsxs)(`div`,{className:`page page--campaigns`,children:[(0,I.jsx)(S,{title:`Campaigns`,description:`The facts you want AI engines to state about ${t.brand}. Memoripy checks every answer against them and marks each claim current, outdated or wrong.`,actions:e.canEdit&&(0,I.jsx)(k,{icon:(0,I.jsx)(w,{}),onClick:()=>_(`new`),children:`New campaign`})}),s.error&&!s.data?(0,I.jsx)(b,{error:s.error,onRetry:s.reload}):s.data?C.length===0?(0,I.jsx)(T,{icon:(0,I.jsx)(f,{}),title:`No campaigns yet`,text:`Create a campaign with the facts you want engines to state, like a new price or a launch.`,action:e.canEdit&&(0,I.jsx)(k,{variant:`secondary`,size:`sm`,icon:(0,I.jsx)(w,{}),onClick:()=>_(`new`),children:`New campaign`})}):(0,I.jsxs)(`div`,{className:`campaigns`,children:[(0,I.jsx)(`ul`,{className:`campaigns__list`,"aria-label":`Campaigns`,children:C.map(e=>(0,I.jsxs)(r,{as:`li`,interactive:!0,selected:E?.id===e.id,children:[(0,I.jsx)(D,{titleAs:`p`,icon:(0,I.jsx)(f,{}),title:(0,I.jsx)(`button`,{type:`button`,"aria-pressed":E?.id===e.id,onClick:()=>p(e.id),children:e.name}),description:e.goal||void 0,action:(0,I.jsx)(x,{tone:J[e.status]??`neutral`,children:Y[e.status]??e.status})}),(0,I.jsxs)(`p`,{className:`campaigns__meta`,children:[e.messages.length,` `,e.messages.length===1?`fact`:`facts`,` · `,e.promptIds.length,` `,e.promptIds.length===1?`prompt`:`prompts`,e.updatedAt?` · updated ${u(e.updatedAt)}`:``]})]},e.id))}),E&&(0,I.jsx)(ee,{campaign:E,prompts:s.data.prompts,canEdit:e.canEdit,onEdit:()=>_(E),onDeleted:()=>{p(null),y()}},E.id)]}):(0,I.jsxs)(A,{label:`Loading campaigns`,className:`campaigns`,children:[(0,I.jsx)(`div`,{className:`campaigns__list`,children:[0,1,2].map(e=>(0,I.jsx)(m,{height:96,radius:12},e))}),(0,I.jsx)(m,{height:420,radius:12})]}),g&&s.data&&(0,I.jsx)(te,{campaign:g===`new`?null:g,prompts:s.data.prompts,onClose:()=>{_(null),n.params.get(`new`)&&O(`campaigns`,{},!0)},onSaved:e=>{_(null),p(e.id),y(),h()},onStale:()=>{_(null),y()}},g===`new`?`new`:`${g.id}:${g.revision}`)]})}function ee({campaign:t,prompts:n,canEdit:r,onEdit:o,onDeleted:c}){let l=s(),u=(0,F.useMemo)(()=>new Map(n.map(e=>[e.id,e])),[n]),d=t.promptIds.map(e=>u.get(e)).filter(e=>!!e);return(0,I.jsxs)(`section`,{className:`campaign`,"aria-labelledby":`campaign-h`,children:[(0,I.jsxs)(`header`,{className:`campaign__head`,children:[(0,I.jsxs)(`div`,{className:`campaign__titles`,children:[(0,I.jsxs)(`div`,{className:`campaign__chips`,children:[(0,I.jsx)(x,{tone:J[t.status]??`neutral`,dot:t.status===`active`,children:Y[t.status]??t.status}),t.launchedOn&&(0,I.jsxs)(`span`,{className:`muted`,children:[`Launched `,i(t.launchedOn)]}),(0,I.jsxs)(`span`,{className:`muted`,children:[`Revision `,t.revision]})]}),(0,I.jsx)(`h2`,{id:`campaign-h`,className:`campaign__name`,children:t.name}),t.goal&&(0,I.jsx)(`p`,{className:`campaign__goal`,children:t.goal})]}),(0,I.jsxs)(`div`,{className:`campaign__actions`,children:[(0,I.jsx)(k,{variant:`secondary`,size:`sm`,icon:(0,I.jsx)(C,{}),onClick:()=>O(`map`,{project:t.id}),children:`On the map`}),r&&(0,I.jsxs)(I.Fragment,{children:[(0,I.jsx)(k,{variant:`secondary`,size:`sm`,icon:(0,I.jsx)(y,{}),onClick:o,children:`Edit`}),(0,I.jsx)(N,{trigger:(0,I.jsx)(k,{variant:`destructive`,size:`sm`,icon:(0,I.jsx)(p,{}),children:`Delete`}),title:`Delete “${t.name}”?`,description:`Engines' claims stop being checked against its facts. Claims already read stay in memory with their history.`,confirmLabel:`Delete campaign`,cancelLabel:`Keep it`,danger:!0,onConfirm:async()=>{try{await a.deleteCampaign(t.id),l(`Deleted “${t.name}”.`),h(),c()}catch(e){throw l(e.message,`error`),e}}})]})]})]}),(0,I.jsx)(`h3`,{className:`campaign__h`,children:`Facts engines should state`}),t.messages.length===0?(0,I.jsx)(`p`,{className:`muted`,children:`No facts yet.`}):(0,I.jsx)(`ol`,{className:`messages`,children:t.messages.map(t=>(0,I.jsxs)(`li`,{className:`message`,children:[(0,I.jsxs)(`p`,{className:`message__subject`,children:[(0,I.jsx)(g,{size:11}),` `,t.subject]}),(0,I.jsx)(`p`,{className:`message__statement`,children:t.statement}),(0,I.jsxs)(`p`,{className:`message__meta`,children:[t.validFrom?`True since ${i(t.validFrom)}`:`True now`,t.url&&(0,I.jsxs)(I.Fragment,{children:[` · `,(0,I.jsxs)(`a`,{href:t.url,target:`_blank`,rel:`noopener noreferrer`,className:`message__url`,children:[t.url.replace(/^https?:\/\//,``),` `,(0,I.jsx)(e,{size:12})]})]})]}),t.phrasings.length>0&&(0,I.jsxs)(`div`,{className:`message__row`,children:[(0,I.jsx)(`span`,{className:`message__label`,children:`Also counts`}),(0,I.jsx)(`span`,{className:`chips`,children:t.phrasings.map(e=>(0,I.jsx)(`span`,{className:`chip`,children:e},e))})]}),t.wrong.length>0&&(0,I.jsxs)(`div`,{className:`message__row`,children:[(0,I.jsx)(`span`,{className:`message__label`,children:`Known wrong`}),(0,I.jsx)(`span`,{className:`chips`,children:t.wrong.map(e=>(0,I.jsx)(`span`,{className:`chip chip--wrong`,children:e},e))})]}),t.history.length>0&&(0,I.jsxs)(`details`,{className:`message__history`,children:[(0,I.jsxs)(`summary`,{children:[(0,I.jsx)(_,{size:13}),` `,t.history.length,` earlier `,t.history.length===1?`version`:`versions`]}),(0,I.jsx)(`ol`,{children:[...t.history].reverse().map((e,t)=>(0,I.jsxs)(`li`,{children:[(0,I.jsx)(`span`,{className:`is-struck`,children:e.statement}),(0,I.jsxs)(`span`,{className:`muted`,children:[` `,`· `,e.validFrom?i(e.validFrom):`—`,` to `,e.validTo?i(e.validTo):`—`]})]},t))})]})]},t.id))}),(0,I.jsxs)(`h3`,{className:`campaign__h`,children:[`Tracked prompts `,(0,I.jsx)(`span`,{className:`muted`,children:d.length})]}),d.length===0?(0,I.jsx)(`p`,{className:`muted`,children:`No prompts tracked for this campaign.`}):(0,I.jsx)(`ul`,{className:`prompts`,children:d.map(e=>(0,I.jsxs)(`li`,{children:[(0,I.jsx)(`span`,{children:e.text}),e.purpose&&(0,I.jsx)(`span`,{className:`muted`,children:e.purpose}),!e.active&&(0,I.jsx)(x,{children:`Paused`})]},e.id))})]})}var Z=e=>e.split(`
`).map(e=>e.trim()).filter(Boolean),Q=0,$=e=>e?e.slice(0,10):``;function te({campaign:e,prompts:n,onClose:r,onSaved:i,onStale:l}){let u=s(),[d,f]=(0,F.useState)(!0),[m,h]=(0,F.useState)(e?.name??``),[g,_]=(0,F.useState)(e?.goal??``),[v,y]=(0,F.useState)(e?.status??`active`),[b,x]=(0,F.useState)($(e?.launchedOn)||new Date().toISOString().slice(0,10)),[S,C]=(0,F.useState)(e?.promptIds??[]),[T,E]=(0,F.useState)(e?.messages.length?e.messages.map(e=>({id:e.id,key:e.id,subject:e.subject,statement:e.statement,url:e.url??``,validFrom:$(e.validFrom),phrasings:e.phrasings.join(`
`),wrong:e.wrong.join(`
`),original:e.statement})):[{key:`new-${Q++}`,subject:``,statement:``,url:``,validFrom:``,phrasings:``,wrong:``}]),[D,O]=(0,F.useState)(!1),[A,j]=(0,F.useState)(null),[N,R]=(0,F.useState)(!1);(0,F.useEffect)(()=>{if(!d){let e=window.setTimeout(r,200);return()=>window.clearTimeout(e)}},[d,r]);let z=(e,t)=>E(n=>n.map(n=>n.key===e?{...n,...t}:n)),B=(0,F.useMemo)(()=>{let e=[];m.trim()||e.push(`Give the campaign a name.`);let t=T.filter(e=>e.subject.trim()||e.statement.trim());return t.length===0&&e.push(`Add at least one fact.`),t.some(e=>!e.statement.trim())&&e.push(`Every fact needs a statement.`),t.some(e=>!e.subject.trim())&&e.push(`Every fact needs a subject.`),T.length>W&&e.push(`At most ${W} facts.`),S.length>G&&e.push(`At most ${G} prompts.`),e},[m,T,S]),V=async()=>{if(B.length){j(B[0]);return}let t={name:m.trim(),goal:g.trim(),status:v,launchedOn:b||null,promptIds:S,messages:T.filter(e=>e.subject.trim()||e.statement.trim()).map(e=>({...e.id?{id:e.id}:{},subject:e.subject.trim().slice(0,q),statement:e.statement.trim().slice(0,K),url:e.url.trim()||null,validFrom:e.validFrom||null,phrasings:Z(e.phrasings),wrong:Z(e.wrong)})),...e?{revision:e.revision}:{}};O(!0),j(null);try{let n=e?await a.updateCampaign(e.id,t):await a.createCampaign(t);u(e?`Saved “${n.campaign.name}”.`:`Created “${n.campaign.name}”.`),i(n.campaign)}catch(e){e instanceof o&&e.status===409?R(!0):j(e.message)}finally{O(!1)}},U=(e,t)=>C(n=>t?[...new Set([...n,e])]:n.filter(t=>t!==e));return(0,I.jsx)(M,{open:d,onOpenChange:f,width:760,title:e?`Edit “${e.name}”`:`New campaign`,description:`Write each fact the way you want engines to say it. Changing a fact's statement keeps the old one in its history.`,closeOnBackdrop:!1,footer:(0,I.jsxs)(I.Fragment,{children:[N&&(0,I.jsxs)(`span`,{className:`editor__stale`,role:`alert`,children:[`Someone changed this campaign since you opened it.`,` `,(0,I.jsx)(`button`,{type:`button`,className:`link-btn`,onClick:l,children:`Reload`})]}),A&&!N&&(0,I.jsx)(`span`,{className:`editor__error`,role:`alert`,children:A}),(0,I.jsx)(k,{variant:`secondary`,onClick:()=>f(!1),children:`Cancel`}),(0,I.jsx)(k,{loading:D,onClick:V,disabled:N,children:e?`Save changes`:`Create campaign`})]}),children:(0,I.jsxs)(`form`,{className:`editor`,onSubmit:e=>{e.preventDefault(),V()},children:[(0,I.jsxs)(`div`,{className:`editor__grid`,children:[(0,I.jsx)(P,{label:`Name`,value:m,onChange:e=>h(e.target.value),maxLength:q,required:!0,"data-autofocus":!0}),(0,I.jsx)(P,{label:`Launched on`,type:`date`,value:b,onChange:e=>x(e.target.value)})]}),(0,I.jsx)(L,{label:`Goal`,optional:!0,value:g,onChange:e=>_(e.target.value),minRows:2,maxRows:4,maxLength:K}),(0,I.jsxs)(`div`,{className:`field`,children:[(0,I.jsx)(`span`,{className:`field__label field__label--wide`,id:`campaign-status`,children:`Status`}),(0,I.jsx)(c,{"aria-labelledby":`campaign-status`,size:`sm`,value:v,onChange:y,options:[{value:`active`,label:`Active`},{value:`paused`,label:`Paused`},{value:`draft`,label:`Draft`}]})]}),(0,I.jsxs)(`fieldset`,{className:`editor__set`,children:[(0,I.jsxs)(`legend`,{children:[`Facts `,(0,I.jsxs)(`span`,{className:`muted`,children:[T.length,` of `,W]})]}),T.map((e,t)=>(0,I.jsxs)(`div`,{className:`editor__message`,children:[(0,I.jsxs)(`div`,{className:`editor__message-head`,children:[(0,I.jsxs)(`span`,{className:`editor__n`,children:[`Fact `,t+1]}),T.length>1&&(0,I.jsx)(k,{variant:`ghost`,size:`sm`,icon:(0,I.jsx)(p,{}),onClick:()=>E(t=>t.filter(t=>t.key!==e.key)),children:`Remove`})]}),(0,I.jsxs)(`div`,{className:`editor__grid`,children:[(0,I.jsx)(P,{label:`Subject`,placeholder:`Pro plan price`,value:e.subject,onChange:t=>z(e.key,{subject:t.target.value}),maxLength:q}),(0,I.jsx)(P,{label:`True from`,type:`date`,optional:!0,value:e.validFrom,onChange:t=>z(e.key,{validFrom:t.target.value})})]}),(0,I.jsx)(L,{label:`Statement`,placeholder:`Acme Pro costs $99 a month.`,value:e.statement,onChange:t=>z(e.key,{statement:t.target.value}),minRows:2,maxRows:5,maxLength:K,counter:!0,hint:e.original&&e.statement.trim()!==e.original?`Saving makes this a new version; the old one moves into its history.`:void 0}),(0,I.jsx)(P,{label:`Source page`,optional:!0,placeholder:`https://acme.example/pricing`,value:e.url,onChange:t=>z(e.key,{url:t.target.value})}),(0,I.jsxs)(`div`,{className:`editor__grid`,children:[(0,I.jsx)(L,{label:`Also counts as current`,optional:!0,hint:`One per line`,value:e.phrasings,onChange:t=>z(e.key,{phrasings:t.target.value}),minRows:2,maxRows:4}),(0,I.jsx)(L,{label:`Known wrong claims`,optional:!0,hint:`One per line`,value:e.wrong,onChange:t=>z(e.key,{wrong:t.target.value}),minRows:2,maxRows:4})]})]},e.key)),(0,I.jsx)(k,{variant:`secondary`,size:`sm`,icon:(0,I.jsx)(w,{}),disabled:T.length>=W,onClick:()=>E(e=>[...e,{key:`new-${Q++}`,subject:``,statement:``,url:``,validFrom:``,phrasings:``,wrong:``}]),children:`Add a fact`})]}),(0,I.jsxs)(`fieldset`,{className:`editor__set`,children:[(0,I.jsxs)(`legend`,{children:[`Prompts to track`,` `,(0,I.jsxs)(`span`,{className:`muted`,children:[t(S.length),` of `,G]})]}),n.length===0?(0,I.jsx)(`p`,{className:`muted`,children:`No tracked prompts yet. Add prompts in the host app first.`}):(0,I.jsx)(`div`,{className:`editor__prompts`,children:n.map(e=>(0,I.jsx)(H,{label:e.text,description:[e.purpose,e.active?null:`paused`].filter(Boolean).join(` · `)||void 0,checked:S.includes(e.id),disabled:!S.includes(e.id)&&S.length>=G,onChange:t=>U(e.id,t.target.checked)},e.id))})]})]})})}export{X as CampaignsScreen};