import{A as e,At as t,B as n,Ct as r,D as i,Dt as a,F as o,G as s,H as c,I as l,J as u,L as d,M as f,N as p,O as m,Q as h,R as g,St as _,U as v,V as y,W as b,X as x,_ as S,_t as C,a as w,at as T,b as E,bt as D,ct as O,d as k,dt as ee,et as A,f as j,ft as M,g as N,h as te,ht as ne,it as P,j as re,kt as ie,l as F,lt as ae,m as I,n as oe,ot as se,p as ce,q as le,st as ue,tt as de,u as fe,ut as pe,v as me,vt as he,wt as L,x as R,xt as ge,y as _e,yt as ve,z as ye}from"./index-BZe8F3Jc.js";import{n as be,t as xe}from"./dialog-clean-BuJDYNkG.js";import{t as Se}from"./text-field-clean-jAjTv1VK.js";import{t as Ce}from"./switch-clean-CZBUvSy0.js";import{t as we}from"./thinking-loader-clean-8XCs3F1t.js";import{n as Te,t as Ee}from"./ProjectPicker-BFlYnvrY.js";var z=t(),De=`__personal__`;function Oe(e){let t=e.filter(e=>e.verdict===`up`&&e.delta).sort((e,t)=>t.delta.value-e.delta.value)[0];if(t)return{impact:`up`,badge:`+${Math.round(t.delta.value)}`};let n=e.find(e=>e.verdict===`down`);return n?{impact:`down`,badge:n.delta?`${Math.round(n.delta.value)}`:`−`}:e.some(e=>e.verdict===`too_early`)?{impact:`too_early`,badge:`…`}:e.some(e=>e.verdict===`no_change`)?{impact:`no_change`,badge:`0`}:e.length?{impact:`not_enough`,badge:`?`}:{impact:null,badge:`·`}}var ke=e=>3.8+Math.max(1,Math.min(10,e))*.62,Ae=e=>Math.min(36,17+Math.sqrt(e)*2.3),je=e=>14+Math.sqrt(Math.max(1,e))*10.5,B=44;function V(e){let t=0x811c9dc5;for(let n=0;n<e.length;n++)t=Math.imul(t^e.charCodeAt(n),16777619);return(t>>>0)%1e4/1e4}function Me(e,t,n,r,i={}){let a=!!i.aeo,o=new Map,s=[];for(let t of e.nodes){if(t.type!==`project`)continue;let e={id:t.id,type:`project`,label:r[t.id]??t.label,projectId:t.id,weight:t.weight,at:t.at??null,r:20,anchors:[],count:0,orbit:0,legend:`hub`};o.set(t.id,e),s.push(e)}let c=new Map;for(let t of e.edges){if(t.type!==`in_project`)continue;let[e,n]=o.get(t.source)?.type===`project`?[t.target,t.source]:[t.source,t.target];c.has(e)||c.set(e,[]),c.get(e).push(n)}let l=[];for(let n of e.nodes){if(n.type!==`memory`)continue;let e=a?i.facts?.(n.id,n)??{truth:!n.action&&(n.source_class===`owner_configuration`||!n.speaker&&n.source_class!==`external_content`),verdict:n.verdict??null,engine:n.speaker??null,messageId:null,action:n.action??null}:null,r=!!e?.action,s=e?r?`action`:e.truth?`truth`:e.verdict??`none`:n.kind??`other`;if(t.kinds&&!t.kinds.has(s)||e&&!e.truth&&!r&&t.engines&&!t.engines.has(e.engine??``)||!t.showReplaced&&n.status===`superseded`)continue;let c={id:n.id,type:`memory`,label:e?.truth&&e.label||n.label,kind:n.kind??`other`,status:n.status??`active`,projectId:n.project_id??null,weight:n.weight,at:n.at??null,r:r?13:e?.truth?ke(n.weight)+2.5:ke(n.weight),anchors:[],count:0,orbit:0,legend:s,truth:e?.truth,verdict:e?.verdict??null,engine:e?.engine??null,messageId:e?.messageId??null,...r?{actionId:e.action.id,...Oe(e.action.outcomes),actionEngines:e.action.outcomes.map(e=>e.engine_label),label:e.action.title||n.label}:{}};o.set(n.id,c),l.push(c)}let u=null;for(let e of l){let t=(c.get(e.id)??(e.projectId?[e.projectId]:[])).map(e=>o.get(e)).filter(e=>!!e&&e.type===`project`);t.length?(e.anchors=t,t.forEach(e=>e.count+=1)):(u||(u={id:De,type:`project`,label:i.personalLabel??`Personal`,projectId:null,weight:6,at:null,r:20,anchors:[],count:0,orbit:0,legend:`hub`,synthetic:!0},o.set(De,u)),e.anchors=[u],u.count+=1)}u&&s.unshift(u);let d=[];if(t.showSessions)for(let t of e.nodes){if(t.type!==`session`)continue;let e=t.project_id?o.get(t.project_id):null,n={id:t.id,type:`session`,label:t.label,app:t.app,projectId:t.project_id??null,weight:t.weight,at:t.at??null,r:4.6,anchors:e&&e.type===`project`?[e]:u?[u]:[],count:0,orbit:0,legend:`session`};o.set(t.id,n),d.push(n)}let f=[],p=(e,t,n,r)=>f.push({id:`${e.type}:${n.id}:${r.id}:${t}`,type:e.type,source:n,target:r}),m=new Map,h=new Map;e.edges.forEach((e,t)=>{let n=o.get(e.source),r=o.get(e.target);n&&r&&(e.type===`replaced_by`&&(n.status===`active`&&r.status===`superseded`&&([n,r]=[r,n]),m.set(n.id,r.id),h.set(r.id,[...h.get(r.id)??[],n.id])),e.type===`from_session`&&(n.type===`session`&&([n,r]=[r,n]),r.type!==`session`)||(e.type===`in_project`&&n.type===`project`&&([n,r]=[r,n]),p(e,t,n,r)))});for(let e of l)e.anchors[0]===u&&u&&p({source:e.id,target:De,type:`in_project`},-1,e,u);if(a){let e=new Map;for(let t of l)t.truth&&t.messageId&&t.status!==`superseded`&&e.set(t.messageId,t);for(let e of l){if(!e.actionId||!e.actionEngines?.length)continue;let t=new Set(e.actionEngines),n=e.anchors[0],r=0;for(let i of l){if(r>=8)break;i.actionId||i.truth||i.status===`superseded`||i.anchors[0]!==n||!t.has(i.engine??``)||(f.push({id:`targets:${e.id}:${i.id}`,type:`targets`,source:e,target:i}),r++)}}for(let t of l){if(t.truth||t.actionId||!t.messageId)continue;let n=e.get(t.messageId);n&&(t.follows=!0,f.push({id:`compares:${t.id}:${n.id}`,type:`compares`,source:t,target:n}))}}let g=new Set(f.filter(e=>e.type===`from_session`).map(e=>e.target.id)),_=d.filter(e=>g.has(e.id));for(let e of d)g.has(e.id)||o.delete(e.id);for(let e of s)e.r=Ae(e.count);for(let e of[...l,..._]){let t=e.anchors[0];if(!t)continue;let n=je(t.count),r=1.08-Math.min(10,e.weight)*.035;e.orbit=e.actionId?t.r+30+V(e.id)*16:e.truth?t.r+B+26+n*(.55+V(e.id)*.35):t.r+B+Math.sqrt(V(e.id))*n*r+(e.type===`session`?n*.35:0)}let v=new Map;for(let e of s)v.set(e.id,e.r+B+je(e.count)+18);let y=s.filter(e=>!e.synthetic);y.length>2&&y.length<=7&&(y=Pe(y,l));let b=Math.max(60,...y.map(e=>v.get(e.id))),x=u?v.get(u.id):0,S=y.length,C=0;if(S===1&&!u)C=0;else if(S>=1){let e=S>=2?(b*2+40)/(2*Math.sin(Math.PI/S)):0;C=Math.max(e,u?x+b+30:0,200)}if(y.forEach((e,t)=>{let r=-Math.PI/2+t/Math.max(1,S)*Math.PI*2+(S===2?Math.PI/2:0),i=C*Math.cos(r)*1.12,a=C*Math.sin(r)*.86,o=n.get(e.id);e.fx=o?.x??i,e.fy=o?.y??a,e.x=e.fx,e.y=e.fy}),u){let e=n.get(u.id);u.fx=e?.x??0,u.fy=e?.y??0,u.x=u.fx,u.y=u.fy}let w=u?x+24:0,T=7,E=()=>(T=T*16807%0x7fffffff,T/0x7fffffff);for(let e of[...l,..._]){let t=n.get(e.id);if(t){e.x=t.x,e.y=t.y;continue}let r=e.anchors.length?e.anchors.reduce((e,t)=>e+(t.x??0),0)/e.anchors.length:0,i=e.anchors.length?e.anchors.reduce((e,t)=>e+(t.y??0),0)/e.anchors.length:0,a=E()*Math.PI*2,o=e.anchors.length>1?10:(e.anchors[0]?.r??0)+(e.orbit-(e.anchors[0]?.r??0))*.45;e.x=r+Math.cos(a)*o,e.y=i+Math.sin(a)*o}let D=[...s,..._,...l],O=new Map,k=(e,t)=>{O.has(e)||O.set(e,new Set),O.get(e).add(t)};for(let e of f)k(e.source.id,e.target.id),k(e.target.id,e.source.id);return{nodes:D,links:f,hubs:s,byId:o,adjacency:O,replacedBy:m,replaces:h,clusterRadius:v,personal:u,bridgeMin:w}}function Ne(e,t){let n=new Set([t]),r=e.byId.get(t);if(!r)return n;if(r.type===`project`){for(let r of e.adjacency.get(t)??[])n.add(r);return n}for(let r of e.adjacency.get(t)??[])n.add(r);let i=new Set([t]),a=[t];for(;a.length;){let t=a.pop(),r=[e.replacedBy.get(t),...e.replaces.get(t)??[]];for(let e of r)e&&!i.has(e)&&(i.add(e),n.add(e),a.push(e))}return n}function Pe(e,t){let n=new Map(e.map((e,t)=>[e.id,t])),r=e.map(()=>e.map(()=>0));for(let e of t){let t=e.anchors.map(e=>n.get(e.id)).filter(e=>e!==void 0);for(let e=0;e<t.length;e++)for(let n=e+1;n<t.length;n++)r[t[e]][t[n]]+=1,r[t[n]][t[e]]+=1}let i=e.length,a=e.map((e,t)=>t),o=-1,s=a.slice(1),c=(e,t)=>{if(t===e.length){let t=[0,...e],n=0;for(let e=0;e<i;e++)n+=r[t[e]][t[(e+1)%i]];n>o&&(o=n,a=t)}else for(let n=t;n<e.length;n++)[e[t],e[n]]=[e[n],e[t]],c(e,t+1),[e[t],e[n]]=[e[n],e[t]]};return c(s,0),a.map(t=>e[t])}function Fe(e,t,n,r){if(isNaN(t)||isNaN(n))return e;var i,a=e._root,o={data:r},s=e._x0,c=e._y0,l=e._x1,u=e._y1,d,f,p,m,h,g,_,v;if(!a)return e._root=o,e;for(;a.length;)if((h=t>=(d=(s+l)/2))?s=d:l=d,(g=n>=(f=(c+u)/2))?c=f:u=f,i=a,!(a=a[_=g<<1|h]))return i[_]=o,e;if(p=+e._x.call(null,a.data),m=+e._y.call(null,a.data),t===p&&n===m)return o.next=a,i?i[_]=o:e._root=o,e;do i=i?i[_]=[,,,,]:e._root=[,,,,],(h=t>=(d=(s+l)/2))?s=d:l=d,(g=n>=(f=(c+u)/2))?c=f:u=f;while((_=g<<1|h)==(v=(m>=f)<<1|p>=d));return i[v]=a,i[_]=o,e}function H(e,t,n,r,i){this.node=e,this.x0=t,this.y0=n,this.x1=r,this.y1=i}function Ie(e){return e[0]}function U(e){return e[1]}function W(e,t,n){var r=new Le(t??Ie,n??U,NaN,NaN,NaN,NaN);return e==null?r:r.addAll(e)}function Le(e,t,n,r,i,a){this._x=e,this._y=t,this._x0=n,this._y0=r,this._x1=i,this._y1=a,this._root=void 0}function Re(e){for(var t={data:e.data},n=t;e=e.next;)n=n.next={data:e.data};return t}var G=W.prototype=Le.prototype;G.copy=function(){var e=new Le(this._x,this._y,this._x0,this._y0,this._x1,this._y1),t=this._root,n,r;if(!t)return e;if(!t.length)return e._root=Re(t),e;for(n=[{source:t,target:e._root=[,,,,]}];t=n.pop();)for(var i=0;i<4;++i)(r=t.source[i])&&(r.length?n.push({source:r,target:t.target[i]=[,,,,]}):t.target[i]=Re(r));return e},G.add=function(e){let t=+this._x.call(null,e),n=+this._y.call(null,e);return Fe(this.cover(t,n),t,n,e)},G.addAll=function(e){Array.isArray(e)||(e=Array.from(e));let t=e.length,n=new Float64Array(t),r=new Float64Array(t),i=1/0,a=i,o=-i,s=o;for(let c=0,l,u,d;c<t;++c)isNaN(u=+this._x.call(null,l=e[c]))||isNaN(d=+this._y.call(null,l))?n[c]=NaN:(n[c]=u,r[c]=d,u<i&&(i=u),u>o&&(o=u),d<a&&(a=d),d>s&&(s=d));if(i>o||a>s)return this;this.cover(i,a).cover(o,s);for(let i=0;i<t;++i)Fe(this,n[i],r[i],e[i]);return this},G.cover=function(e,t){if(isNaN(e=+e)||isNaN(t=+t))return this;var n=this._x0,r=this._y0,i=this._x1,a=this._y1;if(isNaN(n))i=(n=Math.floor(e))+1,a=(r=Math.floor(t))+1;else{for(var o=i-n||1,s=this._root,c,l;n>e||e>=i||r>t||t>=a;)switch(l=(t<r)<<1|e<n,c=[,,,,],c[l]=s,s=c,o*=2,l){case 0:i=n+o,a=r+o;break;case 1:n=i-o,a=r+o;break;case 2:i=n+o,r=a-o;break;case 3:n=i-o,r=a-o}this._root&&this._root.length&&(this._root=s)}return this._x0=n,this._y0=r,this._x1=i,this._y1=a,this},G.data=function(){var e=[];return this.visit(function(t){if(!t.length)do e.push(t.data);while(t=t.next)}),e},G.extent=function(e){return arguments.length?this.cover(+e[0][0],+e[0][1]).cover(+e[1][0],+e[1][1]):isNaN(this._x0)?void 0:[[this._x0,this._y0],[this._x1,this._y1]]},G.find=function(e,t,n){var r,i=this._x0,a=this._y0,o,s,c,l,u=this._x1,d=this._y1,f=[],p=this._root,m,h;for(p&&f.push(new H(p,i,a,u,d)),n==null?n=1/0:(i=e-n,a=t-n,u=e+n,d=t+n,n*=n);m=f.pop();)if(!(!(p=m.node)||(o=m.x0)>u||(s=m.y0)>d||(c=m.x1)<i||(l=m.y1)<a)){if(p.length){var g=(o+c)/2,_=(s+l)/2;f.push(new H(p[3],g,_,c,l),new H(p[2],o,_,g,l),new H(p[1],g,s,c,_),new H(p[0],o,s,g,_)),(h=(t>=_)<<1|e>=g)&&(m=f[f.length-1],f[f.length-1]=f[f.length-1-h],f[f.length-1-h]=m)}else{var v=e-+this._x.call(null,p.data),y=t-+this._y.call(null,p.data),b=v*v+y*y;if(b<n){var x=Math.sqrt(n=b);i=e-x,a=t-x,u=e+x,d=t+x,r=p.data}}}return r},G.remove=function(e){if(isNaN(u=+this._x.call(null,e))||isNaN(d=+this._y.call(null,e)))return this;var t,n=this._root,r,i,a,o=this._x0,s=this._y0,c=this._x1,l=this._y1,u,d,f,p,m,h,g,_;if(!n)return this;if(n.length)for(;;){if((m=u>=(f=(o+c)/2))?o=f:c=f,(h=d>=(p=(s+l)/2))?s=p:l=p,t=n,!(n=n[g=h<<1|m]))return this;if(!n.length)break;(t[g+1&3]||t[g+2&3]||t[g+3&3])&&(r=t,_=g)}for(;n.data!==e;)if(i=n,!(n=n.next))return this;return(a=n.next)&&delete n.next,i?(a?i.next=a:delete i.next,this):t?(a?t[g]=a:delete t[g],(n=t[0]||t[1]||t[2]||t[3])&&n===(t[3]||t[2]||t[1]||t[0])&&!n.length&&(r?r[_]=n:this._root=n),this):(this._root=a,this)},G.removeAll=function(e){for(var t=0,n=e.length;t<n;++t)this.remove(e[t]);return this},G.root=function(){return this._root},G.size=function(){var e=0;return this.visit(function(t){if(!t.length)do++e;while(t=t.next)}),e},G.visit=function(e){var t=[],n,r=this._root,i,a,o,s,c;for(r&&t.push(new H(r,this._x0,this._y0,this._x1,this._y1));n=t.pop();)if(!e(r=n.node,a=n.x0,o=n.y0,s=n.x1,c=n.y1)&&r.length){var l=(a+s)/2,u=(o+c)/2;(i=r[3])&&t.push(new H(i,l,u,s,c)),(i=r[2])&&t.push(new H(i,a,u,l,c)),(i=r[1])&&t.push(new H(i,l,o,s,u)),(i=r[0])&&t.push(new H(i,a,o,l,u))}return this},G.visitAfter=function(e){var t=[],n=[],r;for(this._root&&t.push(new H(this._root,this._x0,this._y0,this._x1,this._y1));r=t.pop();){var i=r.node;if(i.length){var a,o=r.x0,s=r.y0,c=r.x1,l=r.y1,u=(o+c)/2,d=(s+l)/2;(a=i[0])&&t.push(new H(a,o,s,u,d)),(a=i[1])&&t.push(new H(a,u,s,c,d)),(a=i[2])&&t.push(new H(a,o,d,u,l)),(a=i[3])&&t.push(new H(a,u,d,c,l))}n.push(r)}for(;r=n.pop();)e(r.node,r.x0,r.y0,r.x1,r.y1);return this},G.x=function(e){return arguments.length?(this._x=e,this):this._x},G.y=function(e){return arguments.length?(this._y=e,this):this._y};var ze={value:()=>{}};function Be(){for(var e=0,t=arguments.length,n={},r;e<t;++e){if(!(r=arguments[e]+``)||r in n||/[\s.]/.test(r))throw Error(`illegal type: `+r);n[r]=[]}return new Ve(n)}function Ve(e){this._=e}function He(e,t){return e.trim().split(/^|\s+/).map(function(e){var n=``,r=e.indexOf(`.`);if(r>=0&&(n=e.slice(r+1),e=e.slice(0,r)),e&&!t.hasOwnProperty(e))throw Error(`unknown type: `+e);return{type:e,name:n}})}Ve.prototype=Be.prototype={constructor:Ve,on:function(e,t){var n=this._,r=He(e+``,n),i,a=-1,o=r.length;if(arguments.length<2){for(;++a<o;)if((i=(e=r[a]).type)&&(i=Ue(n[i],e.name)))return i}else{if(t!=null&&typeof t!=`function`)throw Error(`invalid callback: `+t);for(;++a<o;)if(i=(e=r[a]).type)n[i]=We(n[i],e.name,t);else if(t==null)for(i in n)n[i]=We(n[i],e.name,null);return this}},copy:function(){var e={},t=this._;for(var n in t)e[n]=t[n].slice();return new Ve(e)},call:function(e,t){if((i=arguments.length-2)>0)for(var n=Array(i),r=0,i,a;r<i;++r)n[r]=arguments[r+2];if(!this._.hasOwnProperty(e))throw Error(`unknown type: `+e);for(a=this._[e],r=0,i=a.length;r<i;++r)a[r].value.apply(t,n)},apply:function(e,t,n){if(!this._.hasOwnProperty(e))throw Error(`unknown type: `+e);for(var r=this._[e],i=0,a=r.length;i<a;++i)r[i].value.apply(t,n)}};function Ue(e,t){for(var n=0,r=e.length,i;n<r;++n)if((i=e[n]).name===t)return i.value}function We(e,t,n){for(var r=0,i=e.length;r<i;++r)if(e[r].name===t){e[r]=ze,e=e.slice(0,r).concat(e.slice(r+1));break}return n!=null&&e.push({name:t,value:n}),e}var K=0,Ge=0,Ke=0,qe=1e3,q,Je,Ye=0,J=0,Xe=0,Y=typeof performance==`object`&&performance.now?performance:Date,Ze=typeof window==`object`&&window.requestAnimationFrame?window.requestAnimationFrame.bind(window):function(e){setTimeout(e,17)};function Qe(){return J||=(Ze($e),Y.now()+Xe)}function $e(){J=0}function et(){this._call=this._time=this._next=null}et.prototype=tt.prototype={constructor:et,restart:function(e,t,n){if(typeof e!=`function`)throw TypeError(`callback is not a function`);n=(n==null?Qe():+n)+(t==null?0:+t),!this._next&&Je!==this&&(Je?Je._next=this:q=this,Je=this),this._call=e,this._time=n,ot()},stop:function(){this._call&&(this._call=null,this._time=1/0,ot())}};function tt(e,t,n){var r=new et;return r.restart(e,t,n),r}function nt(){Qe(),++K;for(var e=q,t;e;)(t=J-e._time)>=0&&e._call.call(void 0,t),e=e._next;--K}function rt(){J=(Ye=Y.now())+Xe,K=Ge=0;try{nt()}finally{K=0,at(),J=0}}function it(){var e=Y.now(),t=e-Ye;t>qe&&(Xe-=t,Ye=e)}function at(){for(var e,t=q,n,r=1/0;t;)t._call?(r>t._time&&(r=t._time),e=t,t=t._next):(n=t._next,t._next=null,t=e?e._next=n:q=n);Je=e,ot(r)}function ot(e){K||(Ge&&=clearTimeout(Ge),e-J>24?(e<1/0&&(Ge=setTimeout(rt,Math.ceil(e-Y.now()-Xe)+1)),Ke&&=clearInterval(Ke)):(Ke||=(Ye=Y.now(),setInterval(it,qe)),K=1,Ze(rt)))}function X(e){return function(){return e}}function Z(e){return(e()-.5)*1e-6}function st(e){return e.x+e.vx}function ct(e){return e.y+e.vy}function lt(e){var t,n,r,i=1,a=1;typeof e!=`function`&&(e=X(e==null?1:+e));function o(){for(var e,o=t.length,c,l,u,d,f,p,m=0;m<a;++m)for(c=W(t,st,ct).visitAfter(s),e=0;e<o;++e)l=t[e],f=n[l.index],p=f*f,u=l.x+l.vx,d=l.y+l.vy,c.visit(h);function h(e,t,n,a,o){var s=e.data,c=e.r,m=f+c;if(s){if(s.index>l.index){var h=u-s.x-s.vx,g=d-s.y-s.vy,_=h*h+g*g;_<m*m&&(h===0&&(h=Z(r),_+=h*h),g===0&&(g=Z(r),_+=g*g),_=(m-(_=Math.sqrt(_)))/_*i,l.vx+=(h*=_)*(m=(c*=c)/(p+c)),l.vy+=(g*=_)*m,s.vx-=h*(m=1-m),s.vy-=g*m)}}else return t>u+m||a<u-m||n>d+m||o<d-m}}function s(e){if(e.data)return e.r=n[e.data.index];for(var t=e.r=0;t<4;++t)e[t]&&e[t].r>e.r&&(e.r=e[t].r)}function c(){if(t){var r,i=t.length,a;for(n=Array(i),r=0;r<i;++r)a=t[r],n[a.index]=+e(a,r,t)}}return o.initialize=function(e,n){t=e,r=n,c()},o.iterations=function(e){return arguments.length?(a=+e,o):a},o.strength=function(e){return arguments.length?(i=+e,o):i},o.radius=function(t){return arguments.length?(e=typeof t==`function`?t:X(+t),c(),o):e},o}function ut(e){return e.index}function dt(e,t){var n=e.get(t);if(!n)throw Error(`node not found: `+t);return n}function ft(e){var t=ut,n=d,r,i=X(30),a,o,s,c,l,u=1;e??=[];function d(e){return 1/Math.min(s[e.source.index],s[e.target.index])}function f(t){for(var n=0,i=e.length;n<u;++n)for(var o=0,s,d,f,p,m,h,g;o<i;++o)s=e[o],d=s.source,f=s.target,p=f.x+f.vx-d.x-d.vx||Z(l),m=f.y+f.vy-d.y-d.vy||Z(l),h=Math.sqrt(p*p+m*m),h=(h-a[o])/h*t*r[o],p*=h,m*=h,f.vx-=p*(g=c[o]),f.vy-=m*g,d.vx+=p*(g=1-g),d.vy+=m*g}function p(){if(o){var n,i=o.length,l=e.length,u=new Map(o.map((e,n)=>[t(e,n,o),e])),d;for(n=0,s=Array(i);n<l;++n)d=e[n],d.index=n,typeof d.source!=`object`&&(d.source=dt(u,d.source)),typeof d.target!=`object`&&(d.target=dt(u,d.target)),s[d.source.index]=(s[d.source.index]||0)+1,s[d.target.index]=(s[d.target.index]||0)+1;for(n=0,c=Array(l);n<l;++n)d=e[n],c[n]=s[d.source.index]/(s[d.source.index]+s[d.target.index]);r=Array(l),m(),a=Array(l),h()}}function m(){if(o)for(var t=0,i=e.length;t<i;++t)r[t]=+n(e[t],t,e)}function h(){if(o)for(var t=0,n=e.length;t<n;++t)a[t]=+i(e[t],t,e)}return f.initialize=function(e,t){o=e,l=t,p()},f.links=function(t){return arguments.length?(e=t,p(),f):e},f.id=function(e){return arguments.length?(t=e,f):t},f.iterations=function(e){return arguments.length?(u=+e,f):u},f.strength=function(e){return arguments.length?(n=typeof e==`function`?e:X(+e),m(),f):n},f.distance=function(e){return arguments.length?(i=typeof e==`function`?e:X(+e),h(),f):i},f}var pt=1664525,mt=0x3c6ef35f,ht=4294967296;function gt(){let e=1;return()=>(e=(pt*e+mt)%ht)/ht}function _t(e){return e.x}function vt(e){return e.y}var yt=10,bt=Math.PI*(3-Math.sqrt(5));function xt(e){var t,n=1,r=.001,i=1-r**(1/300),a=0,o=.6,s=new Map,c=tt(d),l=Be(`tick`,`end`),u=gt();e??=[];function d(){f(),l.call(`tick`,t),n<r&&(c.stop(),l.call(`end`,t))}function f(r){var c,l=e.length,u;r===void 0&&(r=1);for(var d=0;d<r;++d)for(n+=(a-n)*i,s.forEach(function(e){e(n)}),c=0;c<l;++c)u=e[c],u.fx==null?u.x+=u.vx*=o:(u.x=u.fx,u.vx=0),u.fy==null?u.y+=u.vy*=o:(u.y=u.fy,u.vy=0);return t}function p(){for(var t=0,n=e.length,r;t<n;++t){if(r=e[t],r.index=t,r.fx!=null&&(r.x=r.fx),r.fy!=null&&(r.y=r.fy),isNaN(r.x)||isNaN(r.y)){var i=yt*Math.sqrt(.5+t),a=t*bt;r.x=i*Math.cos(a),r.y=i*Math.sin(a)}(isNaN(r.vx)||isNaN(r.vy))&&(r.vx=r.vy=0)}}function m(t){return t.initialize&&t.initialize(e,u),t}return p(),t={tick:f,restart:function(){return c.restart(d),t},stop:function(){return c.stop(),t},nodes:function(n){return arguments.length?(e=n,p(),s.forEach(m),t):e},alpha:function(e){return arguments.length?(n=+e,t):n},alphaMin:function(e){return arguments.length?(r=+e,t):r},alphaDecay:function(e){return arguments.length?(i=+e,t):+i},alphaTarget:function(e){return arguments.length?(a=+e,t):a},velocityDecay:function(e){return arguments.length?(o=1-e,t):1-o},randomSource:function(e){return arguments.length?(u=e,s.forEach(m),t):u},force:function(e,n){return arguments.length>1?(n==null?s.delete(e):s.set(e,m(n)),t):s.get(e)},find:function(t,n,r){var i=0,a=e.length,o,s,c,l,u;for(r==null?r=1/0:r*=r,i=0;i<a;++i)l=e[i],o=t-l.x,s=n-l.y,c=o*o+s*s,c<r&&(u=l,r=c);return u},on:function(e,n){return arguments.length>1?(l.on(e,n),t):l.on(e)}}}function St(){var e,t,n,r,i=X(-30),a,o=1,s=1/0,c=.81;function l(n){var i,a=e.length,o=W(e,_t,vt).visitAfter(d);for(r=n,i=0;i<a;++i)t=e[i],o.visit(f)}function u(){if(e){var t,n=e.length,r;for(a=Array(n),t=0;t<n;++t)r=e[t],a[r.index]=+i(r,t,e)}}function d(e){var t=0,n,r,i=0,o,s,c;if(e.length){for(o=s=c=0;c<4;++c)(n=e[c])&&(r=Math.abs(n.value))&&(t+=n.value,i+=r,o+=r*n.x,s+=r*n.y);e.x=o/i,e.y=s/i}else{n=e,n.x=n.data.x,n.y=n.data.y;do t+=a[n.data.index];while(n=n.next)}e.value=t}function f(e,i,l,u){if(!e.value)return!0;var d=e.x-t.x,f=e.y-t.y,p=u-i,m=d*d+f*f;if(p*p/c<m)return m<s&&(d===0&&(d=Z(n),m+=d*d),f===0&&(f=Z(n),m+=f*f),m<o&&(m=Math.sqrt(o*m)),t.vx+=d*e.value*r/m,t.vy+=f*e.value*r/m),!0;if(!(e.length||m>=s)){(e.data!==t||e.next)&&(d===0&&(d=Z(n),m+=d*d),f===0&&(f=Z(n),m+=f*f),m<o&&(m=Math.sqrt(o*m)));do e.data!==t&&(p=a[e.data.index]*r/m,t.vx+=d*p,t.vy+=f*p);while(e=e.next)}}return l.initialize=function(t,r){e=t,n=r,u()},l.strength=function(e){return arguments.length?(i=typeof e==`function`?e:X(+e),u(),l):i},l.distanceMin=function(e){return arguments.length?(o=e*e,l):Math.sqrt(o)},l.distanceMax=function(e){return arguments.length?(s=e*e,l):Math.sqrt(s)},l.theta=function(e){return arguments.length?(c=e*e,l):Math.sqrt(c)},l}var Q=he(),Ct=.2,wt=4,Tt=e=>Math.max(Ct,Math.min(wt,e)),Et=e=>e<.5?4*e*e*e:1-(-2*e+2)**3/2;function Dt(e,t){let n=[],r=r=>{let i=e.personal;for(let a of n){if(a.type===`project`||!a.anchors.length)continue;let n=0,o=0;for(let e of a.anchors)n+=e.x??0,o+=e.y??0;if(n/=a.anchors.length,o/=a.anchors.length,a.anchors.length>1&&i&&e.bridgeMin>0){let t=n-(i.x??0),r=o-(i.y??0),a=Math.hypot(t,r);if(a<e.bridgeMin){let s=a>1?t/a:1,c=a>1?r/a:0;n=(i.x??0)+s*e.bridgeMin,o=(i.y??0)+c*e.bridgeMin}}let s=a.anchors.length>1?t*3:a.type===`session`?t*.8:t;a.vx=(a.vx??0)+(n-(a.x??0))*s*r,a.vy=(a.vy??0)+(o-(a.y??0))*s*r}};return r.initialize=e=>{n=e},r}function Ot(e){let t=[],n=n=>{for(let r of t){if(r.type===`project`||r.anchors.length!==1||!r.orbit)continue;let t=r.anchors[0],i=(r.x??0)-(t.x??0),a=(r.y??0)-(t.y??0),o=Math.hypot(i,a)||1,s=(r.orbit-o)/o*(r.follows?e*.25:e)*n;r.vx=(r.vx??0)+i*s,r.vy=(r.vy??0)+a*s}};return n.initialize=e=>{t=e},n}function kt(e){let{model:t,positions:n,reducedMotion:r,ref:i}=e,a=(0,z.useRef)(null),o=(0,z.useRef)(null),s=(0,z.useRef)({x:0,y:0,k:1}),c=(0,z.useRef)({w:0,h:0}),l=(0,z.useRef)(null),u=(0,z.useRef)(null),d=(0,z.useRef)(new Map),f=(0,z.useRef)(new Map),p=(0,z.useRef)(new Map),m=(0,z.useRef)(new Map),h=(0,z.useRef)(null),g=(0,z.useRef)(!1),_=(0,z.useRef)(!1),v=(0,z.useRef)(e);v.current=e;let y=`g${(0,z.useId)().replace(/[^a-zA-Z0-9_-]/g,``)}`,b=(0,z.useCallback)(()=>{let{x:e,y:t,k:n}=s.current;o.current?.setAttribute(`transform`,`translate(${e.toFixed(2)},${t.toFixed(2)}) scale(${n.toFixed(4)})`);let r=a.current;r&&(r.style.setProperty(`--k`,String(n)),r.dataset.zoom=n<1.3?`1`:n<2.2?`2`:`3`)},[]),x=(0,z.useCallback)((e,t=650)=>{if(l.current&&cancelAnimationFrame(l.current),v.current.reducedMotion||t<=0){s.current=e,b();return}let n={...s.current},r=performance.now(),i=a=>{let o=Math.min(1,(a-r)/t),c=Et(o);s.current={x:n.x+(e.x-n.x)*c,y:n.y+(e.y-n.y)*c,k:n.k+(e.k-n.k)*c},b(),l.current=o<1?requestAnimationFrame(i):null};l.current=requestAnimationFrame(i)},[b]),S=()=>{let{insets:e}=v.current,{w:t,h:n}=c.current;return{x0:e.left,y0:e.top,w:Math.max(120,t-e.left-e.right),h:Math.max(120,n-e.top-e.bottom)}},C=(0,z.useCallback)((e,t)=>{let n=S(),r=Math.max(40,e.maxX-e.minX),i=Math.max(40,e.maxY-e.minY),a=Tt(Math.min((n.w-72)/r,(n.h-72)/i,1.8)),o=(e.minX+e.maxX)/2,s=(e.minY+e.maxY)/2;x({k:a,x:n.x0+n.w/2-o*a,y:n.y0+n.h/2-s*a},t)},[x]),w=(0,z.useCallback)(()=>{let e=v.current.model,t=1/0,n=1/0,r=-1/0,i=-1/0;for(let a of e.nodes){let e=a.type===`project`?a.r+30:a.r+6;t=Math.min(t,(a.x??0)-e),r=Math.max(r,(a.x??0)+e),n=Math.min(n,(a.y??0)-e),i=Math.max(i,(a.y??0)+e+(a.type===`project`?14:0))}return Number.isFinite(t)?{minX:t,minY:n,maxX:r,maxY:i}:{minX:-200,minY:-200,maxX:200,maxY:200}},[]),T=(0,z.useCallback)(()=>{let e=v.current.model;if(!e.hubs.length)return w();let t=1/0,n=1/0,r=-1/0,i=-1/0;for(let a of e.hubs){let o=e.clusterRadius.get(a.id)??100;t=Math.min(t,(a.x??0)-o),r=Math.max(r,(a.x??0)+o),n=Math.min(n,(a.y??0)-o),i=Math.max(i,(a.y??0)+o)}return{minX:t,minY:n,maxX:r,maxY:i}},[w]),E=e=>({x:(e.x??0)*s.current.k+s.current.x,y:(e.y??0)*s.current.k+s.current.y});(0,z.useImperativeHandle)(i,()=>({zoomBy:e=>{g.current=!0;let t=S(),n=t.x0+t.w/2,r=t.y0+t.h/2,i=Tt(s.current.k*e),a=i/s.current.k;x({k:i,x:n-(n-s.current.x)*a,y:r-(r-s.current.y)*a},260)},fit:()=>{g.current=!1,C(w(),600)},centerOn:(e,t=1.4)=>{let n=v.current.model.byId.get(e);if(!n)return;g.current=!0;let r=S(),i=Math.max(s.current.k,t);x({k:i,x:r.x0+r.w/2-(n.x??0)*i,y:r.y0+r.h/2-(n.y??0)*i},700)}}),[x,C,w]);let D=(0,z.useCallback)(()=>{let e=v.current.model;for(let t of e.nodes){let e=d.current.get(t.id);e&&e.setAttribute(`transform`,`translate(${(t.x??0).toFixed(1)},${(t.y??0).toFixed(1)})`)}for(let t of e.hubs){let e=`translate(${(t.x??0).toFixed(1)},${(t.y??0).toFixed(1)})`;p.current.get(t.id)?.setAttribute(`transform`,e),m.current.get(t.id)?.setAttribute(`transform`,e)}for(let t of e.links){let e=f.current.get(t.id);if(!e)continue;let n=t.source.x??0,r=t.source.y??0,i=t.target.x??0,a=t.target.y??0;if(t.type===`replaced_by`){let e=i-n,o=a-r,s=Math.hypot(e,o)||1,c=t.source.r+2,l=t.target.r+3;s>c+l&&(n+=e/s*c,r+=o/s*c,i-=e/s*l,a-=o/s*l)}e.setAttribute(`x1`,n.toFixed(1)),e.setAttribute(`y1`,r.toFixed(1)),e.setAttribute(`x2`,i.toFixed(1)),e.setAttribute(`y2`,a.toFixed(1))}},[]),O=(0,z.useCallback)(()=>{for(let e of v.current.model.nodes)e.x!=null&&e.y!=null&&n.set(e.id,{x:e.x,y:e.y})},[n]),k=(0,z.useCallback)(()=>{let e=a.current;if(!e)return;let{model:t,selectedId:n,focusKind:r,searchIds:i}=v.current,o=null,s=``,c=null,l=h.current&&t.byId.has(h.current)?h.current:null;if(l){o=Ne(t,l);let e=t.byId.get(l);s=e.type===`project`||e.actionId?`hover-hub`:`hover`,c=l}else r?(o=new Set(t.nodes.filter(e=>e.legend===r||e.type===`project`).map(e=>e.id)),s=`focus`):i?(o=new Set([...i,...t.hubs.map(e=>e.id)]),s=`search`):n&&t.byId.has(n)&&(o=Ne(t,n),s=t.byId.get(n).actionId?`select-quiet`:`select`,c=n);s?e.dataset.dim=s:delete e.dataset.dim;for(let[e,t]of d.current)t.classList.toggle(`is-on`,!!o?.has(e)),t.classList.toggle(`is-selected`,e===n),t.classList.toggle(`is-hover`,e===l);for(let[e,t]of m.current)t.classList.toggle(`is-on`,!!o?.has(e));for(let e of t.links){let t=f.current.get(e.id);if(!t)continue;let n=!!o&&o.has(e.source.id)&&o.has(e.target.id);n&&c&&(s===`hover`||s===`select`)&&(n=e.source.id===c||e.target.id===c||e.type===`replaced_by`),t.classList.toggle(`is-on`,n)}},[]);return(0,z.useEffect)(()=>{k()},[e.selectedId,e.focusKind,e.searchIds,t,k]),(0,z.useLayoutEffect)(()=>{let e=a.current;if(!e)return;let r=e.getBoundingClientRect();c.current={w:r.width,h:r.height};let i=t.nodes.filter(e=>e.type!==`project`&&!n.has(e.id)).length<t.nodes.length*.3,o=xt(t.nodes).velocityDecay(.42).alphaDecay(.022).alpha(i?.3:1).force(`charge`,St().strength(e=>e.type===`project`?-60:e.type===`session`?-8:e.actionId?-40:e.truth?-70:-7-e.r*.9).distanceMax(180).theta(.9)).force(`collide`,lt(e=>e.type===`project`?e.r+22:e.r+2.6).strength(.85).iterations(2)).force(`link`,ft(t.links.filter(e=>e.type!==`in_project`)).distance(e=>e.type===`replaced_by`?26+e.source.r+e.target.r:e.type===`compares`?38+e.source.r+e.target.r:e.type===`targets`?90:e.type===`related`?70:46).strength(e=>e.type===`replaced_by`?.35:e.type===`compares`?.16:e.type===`targets`?.02:e.type===`related`?.015:.03)).force(`anchor`,Dt(t,.03)).force(`orbit`,Ot(.12)).on(`tick`,D).on(`end`,()=>{O(),g.current||C(w(),900)});if(u.current=o,_.current&&i||(C(T(),0),_.current=!0),v.current.reducedMotion){o.stop(),o.alpha(1);for(let e=0;e<320;e++)o.tick();D(),O(),g.current||C(w(),0)}else D();return k(),()=>{o.stop(),O(),u.current=null}},[t,n,D,C,w,T,O,k]),(0,z.useEffect)(()=>{let e=a.current;if(!e)return;let t=new ResizeObserver(()=>{let t=e.getBoundingClientRect();c.current={w:t.width,h:t.height},g.current||C(u.current&&u.current.alpha()>.05?T():w(),0)});return t.observe(e),()=>t.disconnect()},[C,w,T]),(0,z.useEffect)(()=>{let e=a.current;if(!e)return;let t=t=>{t.preventDefault(),g.current=!0,l.current&&cancelAnimationFrame(l.current);let n=e.getBoundingClientRect(),r=t.clientX-n.left,i=t.clientY-n.top,a=t.deltaMode===1?t.deltaY*16:t.deltaY,o=Tt(s.current.k*Math.exp(-a*(t.ctrlKey?.01:.0016))),c=o/s.current.k;s.current={k:o,x:r-(r-s.current.x)*c,y:i-(i-s.current.y)*c},b(),v.current.onHover(null)};e.addEventListener(`wheel`,t,{passive:!1});let n=null,r=(t,n)=>{let r=e.getBoundingClientRect();return{x:(t-r.left-s.current.x)/s.current.k,y:(n-r.top-s.current.y)/s.current.k}},i=t=>{if(t.button!==0)return;let r=t.target.closest(`[data-id]`);n={mode:r?`node`:`pan`,id:r?.dataset.id,sx:t.clientX,sy:t.clientY,ox:s.current.x,oy:s.current.y,moved:!1,pointer:t.pointerId},e.setPointerCapture(t.pointerId)},o=t=>{if(!n||t.pointerId!==n.pointer)return;let i=t.clientX-n.sx,a=t.clientY-n.sy;if(!(!n.moved&&Math.hypot(i,a)<4)){if(n.moved||(n.moved=!0,g.current=!0,h.current=null,v.current.onHover(null),e.classList.add(n.mode===`pan`?`is-panning`:`is-dragging`),n.mode===`node`&&u.current&&!v.current.reducedMotion&&u.current.alphaTarget(.12).restart()),n.mode===`pan`)l.current&&cancelAnimationFrame(l.current),s.current={...s.current,x:n.ox+i,y:n.oy+a},b();else if(n.id){let e=v.current.model.byId.get(n.id);if(!e)return;let i=r(t.clientX,t.clientY);e.fx=i.x,e.fy=i.y,v.current.reducedMotion&&u.current&&(e.x=i.x,e.y=i.y,u.current.alpha(.3),u.current.tick(3),D())}}},c=t=>{if(!n||t.pointerId!==n.pointer)return;let r=n;n=null,e.classList.remove(`is-panning`,`is-dragging`);try{e.releasePointerCapture(t.pointerId)}catch{}let i=v.current;if(r.mode===`node`&&r.id){let e=i.model.byId.get(r.id);if(!e)return;if(r.moved){e.type!==`project`&&(e.fx=null,e.fy=null),u.current?.alphaTarget(0),O();return}e.type===`memory`?i.onSelect(e.id):e.type===`project`&&!e.synthetic&&i.onHubClick(e.id)}else r.moved||i.onSelect(null)},d=e=>{if(n?.moved)return;let t=e.target.closest(`[data-id]`)?.dataset.id??null;if(t===h.current)return;h.current=t,k();let r=t?v.current.model.byId.get(t):null;if(r){let e=E(r);v.current.onHover({node:r,x:e.x,y:e.y})}else v.current.onHover(null)},f=()=>{n?.moved||(h.current=null,k(),v.current.onHover(null))};return e.addEventListener(`pointerdown`,i),e.addEventListener(`pointermove`,o),e.addEventListener(`pointerup`,c),e.addEventListener(`pointercancel`,c),e.addEventListener(`pointerover`,d),e.addEventListener(`pointerleave`,f),()=>{e.removeEventListener(`wheel`,t),e.removeEventListener(`pointerdown`,i),e.removeEventListener(`pointermove`,o),e.removeEventListener(`pointerup`,c),e.removeEventListener(`pointercancel`,c),e.removeEventListener(`pointerover`,d),e.removeEventListener(`pointerleave`,f)}},[b,k,D,O]),(0,z.useEffect)(()=>()=>{l.current&&cancelAnimationFrame(l.current)},[]),(0,Q.jsxs)(`svg`,{ref:a,className:`graph`,role:`application`,"aria-roledescription":`memory map`,"aria-label":e.ariaLabel,tabIndex:0,onKeyDown:e=>{let t=(e,t)=>{g.current=!0,x({...s.current,x:s.current.x+e,y:s.current.y+t},160)},n=i&&typeof i==`object`?i.current:null;switch(e.key){case`+`:case`=`:n?.zoomBy(1.3);break;case`-`:case`_`:n?.zoomBy(1/1.3);break;case`0`:n?.fit();break;case`ArrowLeft`:t(80,0);break;case`ArrowRight`:t(-80,0);break;case`ArrowUp`:t(0,80);break;case`ArrowDown`:t(0,-80);break;case`Escape`:v.current.onSelect(null);break;default:return}e.preventDefault()},"data-reduced":r||void 0,children:[(0,Q.jsxs)(`defs`,{children:[(0,Q.jsx)(`marker`,{id:`${y}-arrow`,viewBox:`0 0 10 10`,refX:`8.5`,refY:`5`,markerWidth:`7`,markerHeight:`7`,markerUnits:`userSpaceOnUse`,orient:`auto`,children:(0,Q.jsx)(`path`,{d:`M1 1.2 9 5 1 8.8Z`,className:`arrow-head`})}),(0,Q.jsxs)(`radialGradient`,{id:`${y}-halo`,children:[(0,Q.jsx)(`stop`,{offset:`0%`,className:`halo-stop-0`}),(0,Q.jsx)(`stop`,{offset:`100%`,className:`halo-stop-1`})]})]}),(0,Q.jsx)(`g`,{ref:o,children:(0,Q.jsx)(At,{model:t,arrowId:`${y}-arrow`,haloId:`${y}-halo`,nodeEls:d.current,linkEls:f.current,haloEls:p.current,hubLabelEls:m.current})})]})}var At=(0,z.memo)(function({model:e,arrowId:t,haloId:n,nodeEls:r,linkEls:i,haloEls:a,hubLabelEls:o}){let s=e=>t=>{t?r.set(e,t):r.delete(e)},c=e=>t=>{t?i.set(e,t):i.delete(e)},l=e.nodes.filter(e=>e.type===`session`),u=e.nodes.filter(e=>e.type===`memory`),d=e=>e.status===`superseded`?0:e.actionId?2:1;u.sort((e,t)=>d(e)-d(t));let f=e.hubs;return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(`g`,{className:`links`,children:e.links.map(e=>(0,Q.jsx)(`line`,{ref:c(e.id),className:`link link--${e.type}`,markerEnd:e.type===`replaced_by`?`url(#${t})`:void 0},e.id))}),(0,Q.jsx)(`g`,{className:`hub-halos`,"aria-hidden":`true`,children:f.map(e=>(0,Q.jsx)(`circle`,{ref:t=>{t?a.set(e.id,t):a.delete(e.id)},className:`hub-halo${e.synthetic?` hub-halo--personal`:``}`,r:e.r*2.8,fill:`url(#${n})`},e.id))}),(0,Q.jsxs)(`g`,{className:`nodes`,children:[f.map(e=>(0,Q.jsxs)(`g`,{ref:s(e.id),className:`node node--hub${e.synthetic?` node--personal`:``}`,"data-id":e.id,"aria-label":e.label,children:[(0,Q.jsx)(`circle`,{className:`hub-core`,r:e.r}),(0,Q.jsx)(`text`,{className:`hub-count`,dy:`0.36em`,textAnchor:`middle`,style:{fontSize:Math.max(9,e.r*.56)},children:e.count})]},e.id)),l.map(e=>(0,Q.jsx)(`g`,{ref:s(e.id),className:`node node--session`,"data-id":e.id,"data-app":e.app,children:(0,Q.jsx)(`rect`,{className:`session-shape`,x:-e.r,y:-e.r,width:e.r*2,height:e.r*2,rx:1.6})},e.id)),u.map(e=>e.actionId?(0,Q.jsxs)(`g`,{ref:s(e.id),className:`node node--memory node--action node--w-hi`,"data-id":e.id,"data-impact":e.impact??`none`,children:[(0,Q.jsx)(`rect`,{className:`action-pill`,x:-18,y:-10.5,width:36,height:21,rx:4}),(0,Q.jsx)(`text`,{className:`action-badge`,dy:`0.35em`,textAnchor:`middle`,children:e.badge}),(0,Q.jsx)(`text`,{className:`node-label`,y:11,dy:`1.25em`,textAnchor:`middle`,children:e.label.length>34?`${e.label.slice(0,33).trimEnd()}…`:e.label})]},e.id):(0,Q.jsxs)(`g`,{ref:s(e.id),className:`node node--memory${e.status===`superseded`?` is-replaced`:``}${e.weight>=6?` node--w-hi`:``}${e.truth?` node--truth`:``}`,"data-id":e.id,"data-kind":e.legend===e.kind?e.kind:void 0,"data-verdict":e.truth||e.legend===e.kind?void 0:e.verdict??`none`,children:[(0,Q.jsx)(`circle`,{className:`hit`,r:Math.max(e.r+4,9)}),e.truth?(0,Q.jsx)(jt,{r:e.r}):e.legend===e.kind?(0,Q.jsx)(Nt,{kind:e.kind,r:e.r}):(0,Q.jsx)(Mt,{verdict:e.verdict??null,r:e.r}),(0,Q.jsx)(`text`,{className:`node-label`,y:e.r,dy:`1.25em`,textAnchor:`middle`,children:e.label.length>40?`${e.label.slice(0,39).trimEnd()}…`:e.label})]},e.id))]}),(0,Q.jsx)(`g`,{className:`hub-labels`,"aria-hidden":`true`,children:f.map(e=>(0,Q.jsx)(`g`,{ref:t=>{t?o.set(e.id,t):o.delete(e.id)},className:`hub-label-g`,children:(0,Q.jsx)(`text`,{className:`hub-label`,y:e.r,dy:`1.45em`,textAnchor:`middle`,children:e.label})},e.id))})]})});function jt({r:e}){let t=e*1.18,n=t*.866;return(0,Q.jsx)(`path`,{className:`shape shape--truth`,d:`M0 ${-t} L${n} ${-t/2} L${n} ${t/2} L0 ${t} L${-n} ${t/2} L${-n} ${-t/2}Z`})}function Mt({verdict:e,r:t}){if(e===`current`)return(0,Q.jsx)(`circle`,{className:`shape`,r:t});if(e===`outdated`){let e=t*1.72;return(0,Q.jsx)(`rect`,{className:`shape`,x:-e/2,y:-e/2,width:e,height:e,rx:e*.2})}if(e===`wrong`){let e=t*1.05,n=t*.42;return(0,Q.jsx)(`path`,{className:`shape`,d:`M${-e} ${-e+n} L${-e+n} ${-e} L0 ${-n} L${e-n} ${-e} L${e} ${-e+n} L${n} 0 L${e} ${e-n} L${e-n} ${e} L0 ${n} L${-e+n} ${e} L${-e} ${e-n} L${-n} 0Z`})}return(0,Q.jsx)(`circle`,{className:`shape shape--none`,r:t*.85})}function Nt({kind:e,r:t}){if(e===`constraint`){let e=t*1.75;return(0,Q.jsx)(`rect`,{className:`shape`,x:-e/2,y:-e/2,width:e,height:e,rx:e*.12,transform:`rotate(45)`})}if(e===`decision`){let e=t*1.78;return(0,Q.jsx)(`rect`,{className:`shape`,x:-e/2,y:-e/2,width:e,height:e,rx:e*.26})}return(0,Q.jsx)(`circle`,{className:`shape`,r:t})}function Pt(e,t){let n=e.split(/(\s+)/).filter(e=>e.length),r=t.split(/(\s+)/).filter(e=>e.length);if(n.length*r.length>4e4)return[{text:e,type:`removed`},{text:` `,type:`same`},{text:t,type:`added`}];let i=Array.from({length:n.length+1},()=>Array(r.length+1).fill(0));for(let e=n.length-1;e>=0;e--)for(let t=r.length-1;t>=0;t--)i[e][t]=n[e]===r[t]?i[e+1][t+1]+1:Math.max(i[e+1][t],i[e][t+1]);let a=[],o=(e,t)=>{let n=a[a.length-1];n&&n.type===t?n.text+=e:a.push({text:e,type:t})},s=0,c=0;for(;s<n.length&&c<r.length;)n[s]===r[c]?(o(n[s],`same`),s++,c++):i[s+1][c]>=i[s][c+1]?(o(n[s],`removed`),s++):(o(r[c],`added`),c++);for(;s<n.length;)o(n[s++],`removed`);for(;c<r.length;)o(r[c++],`added`);return a.map(e=>e.type!==`same`&&!e.text.trim()?{...e,type:`same`}:e)}function Ft({orientation:e=`vertical`,type:t=`hover`,fade:n=!1,maxHeight:r,viewportRef:i,onScroll:a,className:o,style:s,children:c,"aria-label":l,"aria-labelledby":u,ref:d,...f}){let p=(0,z.useRef)(null),m=(0,z.useRef)(null),h=(0,z.useRef)(null),g=(0,z.useRef)({y:null,x:null}),_=(0,z.useRef)(0),v=(0,z.useRef)(null),[y,b]=(0,z.useState)(!1),x=e!==`horizontal`,S=e!==`vertical`,C=(0,z.useCallback)(()=>{let e=m.current,t=p.current;if(!e||!t)return;let n=getComputedStyle(t),r=n.direction===`rtl`,i=parseFloat(n.getPropertyValue(`--ui-sac-fade`))||24,a={y:x&&e.scrollHeight-e.clientHeight>1,x:S&&e.scrollWidth-e.clientWidth>1};for(let n of[`y`,`x`]){t.toggleAttribute(`data-scroll-${n}`,a[n]);let o=g.current[n],s=o?.parentElement;if(!a[n]||!o||!s)continue;let c=n===`y`?e.clientHeight:e.clientWidth,l=n===`y`?e.scrollHeight:e.scrollWidth,u=Math.abs(n===`y`?e.scrollTop:e.scrollLeft),d=n===`y`?s.clientHeight:s.clientWidth,f=Math.max(Math.min(24,d),Math.round(d*c/l)),p=l-c>0?(d-f)*Math.min(u,l-c)/(l-c):0;n===`y`?(o.style.height=`${f}px`,o.style.transform=`translate3d(0, ${p}px, 0)`):(o.style.width=`${f}px`,o.style.transform=`translate3d(${r?-p:p}px, 0, 0)`);let m=l-c-u;t.style.setProperty(`--ui-sac-${n}-start`,`${Math.min(u,i)}px`),t.style.setProperty(`--ui-sac-${n}-end`,`${Math.min(Math.max(m,0),i)}px`)}a.y||(t.style.setProperty(`--ui-sac-y-start`,`0px`),t.style.setProperty(`--ui-sac-y-end`,`0px`)),a.x||(t.style.setProperty(`--ui-sac-x-start`,`0px`),t.style.setProperty(`--ui-sac-x-end`,`0px`)),b(a.x||a.y)},[S,x]);(0,z.useLayoutEffect)(()=>{if(C(),typeof ResizeObserver>`u`)return;let e=new ResizeObserver(()=>C());return m.current&&e.observe(m.current),h.current&&e.observe(h.current),()=>e.disconnect()},[C]),(0,z.useEffect)(()=>()=>window.clearTimeout(_.current),[]);let w=e=>{C();let t=p.current;t&&(t.setAttribute(`data-scrolling`,``),window.clearTimeout(_.current),_.current=window.setTimeout(()=>t.removeAttribute(`data-scrolling`),800)),a?.(e)},T=e=>t=>{let n=m.current,r=g.current[e],i=r?.parentElement;if(t.button!==0||!n||!r||!i)return;t.preventDefault(),t.stopPropagation();let a=i.getBoundingClientRect(),o=e===`y`?a.height/(i.offsetHeight||1):a.width/(i.offsetWidth||1),s=e===`y`?i.clientHeight:i.clientWidth,c=e===`y`?r.offsetHeight:r.offsetWidth,l=e===`y`?n.scrollHeight-n.clientHeight:n.scrollWidth-n.clientWidth;v.current={axis:e,from:e===`y`?t.clientY:t.clientX,start:e===`y`?n.scrollTop:n.scrollLeft,per:l/Math.max(1,s-c)/(o||1)},r.setPointerCapture(t.pointerId),p.current?.setAttribute(`data-dragging`,``)},E=e=>{let t=v.current,n=m.current;if(!t||!n)return;let r=((t.axis===`y`?e.clientY:e.clientX)-t.from)*t.per;t.axis===`y`?n.scrollTop=t.start+r:n.scrollLeft=t.start+r},D=()=>{v.current=null,p.current?.removeAttribute(`data-dragging`)},O=e=>t=>{let n=m.current,r=g.current[e];if(t.button!==0||!n||!r||t.target===r)return;t.preventDefault();let i=r.getBoundingClientRect(),a=e===`y`?t.clientY<i.top:getComputedStyle(n).direction===`rtl`?t.clientX>i.right:t.clientX<i.left,o=(e===`y`?n.clientHeight:n.clientWidth)*.9*(a?-1:1),s=e===`x`&&getComputedStyle(n).direction===`rtl`?-1:1,c=!window.matchMedia?.(`(prefers-reduced-motion: reduce)`).matches;n.scrollBy({[e===`y`?`top`:`left`]:o*s,behavior:c?`smooth`:`auto`})},k=(0,z.useCallback)(e=>{m.current=e,It(i,e)},[i]),ee=(0,z.useCallback)(e=>{p.current=e,It(d,e)},[d]),A=e=>(0,Q.jsx)(`div`,{className:`ui-sac__bar`,"data-axis":e,"aria-hidden":`true`,onPointerDown:O(e),children:(0,Q.jsx)(`div`,{className:`ui-sac__thumb`,ref:t=>{g.current[e]=t},onPointerDown:T(e),onPointerMove:E,onPointerUp:D,onPointerCancel:D,onLostPointerCapture:D})});return(0,Q.jsxs)(`div`,{ref:ee,className:[`ui-sac`,o].filter(Boolean).join(` `),"data-orientation":e,"data-type":t,"data-fade":n?``:void 0,style:r==null?s:{maxHeight:r,...s},...f,children:[(0,Q.jsx)(`style`,{href:`ui-scroll-area-clean`,precedence:`default`,children:Lt}),(0,Q.jsx)(`div`,{ref:k,className:`ui-sac__viewport`,tabIndex:y?0:void 0,role:l||u?`region`:void 0,"aria-label":l,"aria-labelledby":u,onScroll:w,children:(0,Q.jsx)(`div`,{ref:h,className:`ui-sac__content`,children:c})}),x&&A(`y`),S&&A(`x`)]})}function It(e,t){typeof e==`function`?e(t):e&&(e.current=t)}var Lt=`
/* The fades' lengths animate as you near an end */
@property --ui-sac-y-start { syntax: "<length>"; inherits: true; initial-value: 0px; }
@property --ui-sac-y-end { syntax: "<length>"; inherits: true; initial-value: 0px; }
@property --ui-sac-x-start { syntax: "<length>"; inherits: true; initial-value: 0px; }
@property --ui-sac-x-end { syntax: "<length>"; inherits: true; initial-value: 0px; }

/* Colors and sizes as variables – override them on .ui-sac (see Theming in the docs) */
.ui-sac {
  --ui-sac-thumb: rgba(0, 0, 0, 0.2);
  --ui-sac-thumb-hover: rgba(0, 0, 0, 0.34);
  --ui-sac-thumb-active: rgba(0, 0, 0, 0.45);
  --ui-sac-size: 5px;
  --ui-sac-size-hover: 7px;
  --ui-sac-inset: 2px;
  --ui-sac-fade: 24px;
  --ui-sac-focus: var(--aui-focus, rgba(0, 96, 226, 0.7));
  --ui-sac-ease: var(--aui-ease, cubic-bezier(0.22, 1, 0.36, 1));

  /* A column, so a height or max-height on the box is what the viewport fills */
  position: relative;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
  min-width: 0;
  min-height: 0;
  overflow: hidden;
}
.ui-sac *, .ui-sac *::before, .ui-sac *::after { box-sizing: border-box; }

/* The element that scrolls: the browser's own scrolling, its bar hidden – ours is drawn on top */
.ui-sac__viewport {
  flex: 1 1 auto;
  min-width: 0;
  min-height: 0;
  border-radius: inherit;
  overflow: hidden;
  overscroll-behavior: contain;
  scrollbar-width: none;
  -webkit-overflow-scrolling: touch;
}
.ui-sac__viewport::-webkit-scrollbar { display: none; }
.ui-sac[data-orientation="vertical"] > .ui-sac__viewport { overflow-y: auto; }
.ui-sac[data-orientation="horizontal"] > .ui-sac__viewport { overflow-x: auto; }
.ui-sac[data-orientation="both"] > .ui-sac__viewport { overflow: auto; }
.ui-sac__viewport:focus { outline: none; }
/* Inside the box, so no card edge or overflow cuts it */
.ui-sac__viewport:focus-visible { outline: 2px solid var(--ui-sac-focus); outline-offset: -2px; }

/* Sideways the content keeps its natural width, so a wide row really overflows; text still wraps at the box */
.ui-sac:not([data-orientation="vertical"]) .ui-sac__content { min-width: fit-content; }

/* Soft fades where there is more – a mask, so it works on any background */
.ui-sac[data-fade][data-scroll-y] > .ui-sac__viewport {
  -webkit-mask-image: linear-gradient(to bottom, transparent, #000 var(--ui-sac-y-start), #000 calc(100% - var(--ui-sac-y-end)), transparent);
  mask-image: linear-gradient(to bottom, transparent, #000 var(--ui-sac-y-start), #000 calc(100% - var(--ui-sac-y-end)), transparent);
}
.ui-sac[data-fade][data-scroll-x]:not([data-scroll-y]) > .ui-sac__viewport {
  -webkit-mask-image: linear-gradient(to right, transparent, #000 var(--ui-sac-x-start), #000 calc(100% - var(--ui-sac-x-end)), transparent);
  mask-image: linear-gradient(to right, transparent, #000 var(--ui-sac-x-start), #000 calc(100% - var(--ui-sac-x-end)), transparent);
}
.ui-sac[data-fade][dir="rtl"][data-scroll-x]:not([data-scroll-y]) > .ui-sac__viewport,
[dir="rtl"] .ui-sac[data-fade][data-scroll-x]:not([data-scroll-y]) > .ui-sac__viewport {
  -webkit-mask-image: linear-gradient(to left, transparent, #000 var(--ui-sac-x-start), #000 calc(100% - var(--ui-sac-x-end)), transparent);
  mask-image: linear-gradient(to left, transparent, #000 var(--ui-sac-x-start), #000 calc(100% - var(--ui-sac-x-end)), transparent);
}
.ui-sac[data-fade] {
  transition: --ui-sac-y-start 160ms ease, --ui-sac-y-end 160ms ease, --ui-sac-x-start 160ms ease, --ui-sac-x-end 160ms ease;
}

/* The bar: a 10px strip over the content's edge, the thumb in it – hidden until there is something to scroll */
.ui-sac__bar {
  position: absolute;
  z-index: 1;
  display: none;
  opacity: 0;
  touch-action: none;
  user-select: none;
  transition: opacity 280ms var(--ui-sac-ease);
}
.ui-sac__bar[data-axis="y"] { top: var(--ui-sac-inset); bottom: var(--ui-sac-inset); inset-inline-end: 0; width: 10px; }
.ui-sac__bar[data-axis="x"] { left: var(--ui-sac-inset); right: var(--ui-sac-inset); bottom: 0; height: 10px; }
/* Both bars: each stops short of the corner the other one runs into */
.ui-sac[data-scroll-y][data-scroll-x] > .ui-sac__bar[data-axis="y"] { bottom: 10px; }
.ui-sac[data-scroll-y][data-scroll-x] > .ui-sac__bar[data-axis="x"] { inset-inline-end: 10px; }
.ui-sac[data-scroll-y] > .ui-sac__bar[data-axis="y"], .ui-sac[data-scroll-x] > .ui-sac__bar[data-axis="x"] { display: block; }

.ui-sac__thumb {
  position: absolute;
  border-radius: 999px;
  background: var(--ui-sac-thumb);
  cursor: default;
  transition: background-color 150ms ease, width 150ms var(--ui-sac-ease), height 150ms var(--ui-sac-ease);
  will-change: transform;
}
/* A wider, invisible grab area around the thin thumb */
.ui-sac__thumb::before { content: ""; position: absolute; inset: -4px; }
.ui-sac__bar[data-axis="y"] > .ui-sac__thumb { top: 0; inset-inline-end: var(--ui-sac-inset); width: var(--ui-sac-size); }
.ui-sac__bar[data-axis="x"] > .ui-sac__thumb { inset-inline-start: 0; bottom: var(--ui-sac-inset); height: var(--ui-sac-size); }
.ui-sac__bar[data-axis="y"]:hover > .ui-sac__thumb, .ui-sac[data-dragging] > .ui-sac__bar[data-axis="y"] > .ui-sac__thumb { width: var(--ui-sac-size-hover); }
.ui-sac__bar[data-axis="x"]:hover > .ui-sac__thumb, .ui-sac[data-dragging] > .ui-sac__bar[data-axis="x"] > .ui-sac__thumb { height: var(--ui-sac-size-hover); }
.ui-sac__bar:hover > .ui-sac__thumb { background: var(--ui-sac-thumb-hover); }
.ui-sac[data-dragging] .ui-sac__thumb { background: var(--ui-sac-thumb-active); }
.ui-sac[data-dragging] { user-select: none; }

/* When it shows: hover – while the pointer is over the box or it scrolls · scroll – only while it scrolls · always */
.ui-sac[data-type="always"] > .ui-sac__bar,
.ui-sac[data-scrolling] > .ui-sac__bar,
.ui-sac[data-dragging] > .ui-sac__bar { opacity: 1; transition-duration: 120ms; }
@media (hover: hover) {
  .ui-sac[data-type="hover"]:hover > .ui-sac__bar { opacity: 1; transition-duration: 120ms; }
}
/* Faded out it lets the pointer through to the content under it */
.ui-sac > .ui-sac__bar { pointer-events: none; }
.ui-sac:is([data-type="always"], [data-scrolling], [data-dragging]) > .ui-sac__bar { pointer-events: auto; }
@media (hover: hover) {
  .ui-sac[data-type="hover"]:hover > .ui-sac__bar { pointer-events: auto; }
}

/* Touch screens: the finger scrolls the content – the bar only shows where you are, a little thicker */
@media (pointer: coarse) {
  .ui-sac { --ui-sac-size: 4px; --ui-sac-size-hover: 4px; }
  .ui-sac > .ui-sac__bar { pointer-events: none; }
}

@media (prefers-reduced-motion: reduce) {
  .ui-sac__bar, .ui-sac__thumb, .ui-sac[data-fade] { transition-duration: 1ms !important; }
}

/* Windows high contrast: the thumb keeps a system color */
@media (forced-colors: active) {
  .ui-sac__thumb { background: CanvasText; }
}

/* Dark mode: follows a .dark class or data-theme="dark" on any ancestor, e.g. <html> */
:where(.dark, [data-theme="dark"]) .ui-sac {
  --ui-sac-thumb: rgba(255, 255, 255, 0.2);
  --ui-sac-thumb-hover: rgba(255, 255, 255, 0.34);
  --ui-sac-thumb-active: rgba(255, 255, 255, 0.46);
  --ui-sac-focus: var(--aui-focus, rgba(77, 141, 255, 0.8));
}
`,Rt=300,zt=120,$={current:null,warmUntil:0};function Bt({content:e,shortcut:t,children:n,side:r=`top`,align:i=`center`,offset:a=6,delay:o=500,disabled:s,open:c,onOpenChange:l,className:u}){let d=(0,z.useId)(),f=`${d}-tip`,p=`${d}-keys`,m=(0,z.useRef)(null),h=(0,z.useRef)(null),g=(0,z.useRef)(0),_=(0,z.useRef)(!1),[v,y]=(0,z.useState)(!1),[b,x]=(0,z.useState)(!1),[S,C]=(0,z.useState)(!1),w=e==null||typeof e==`boolean`||e===``,T=!s&&!w&&(c??v),E=(0,z.useRef)(()=>{});E.current=e=>{window.clearTimeout(g.current),c===void 0&&y(e),e!==T&&l?.(e)};let D=(0,z.useRef)({close:()=>E.current(!1)}),O=e=>{window.clearTimeout(g.current);let t=m.current;if(s||w||_.current||!t||t.getAttribute(`aria-expanded`)===`true`)return;let n=$.current&&$.current!==D.current||Date.now()<$.warmUntil;e||n?(x(!!n),E.current(!0)):g.current=window.setTimeout(()=>{x(!1),E.current(!0)},Math.max(0,o))},k=(e=!1)=>{window.clearTimeout(g.current),e?g.current=window.setTimeout(()=>E.current(!1),zt):E.current(!1)};if((0,z.useEffect)(()=>{if(!T)return;let t=D.current;$.current&&$.current!==t&&$.current.close(),$.current=t;let n=m.current,r=(n?.getAttribute(`aria-label`)||n?.textContent||``).trim();return C(typeof e==`string`&&e.trim()===r),()=>{$.current===t&&($.current=null,$.warmUntil=Date.now()+Rt)}},[T]),(0,z.useEffect)(()=>()=>window.clearTimeout(g.current),[]),(0,z.useLayoutEffect)(()=>{let e=h.current;if(!T||!e)return;Vt(e);let t=()=>{let t=m.current;t&&Ut(e,t,r,i,a)};t(),window.addEventListener(`resize`,t),window.addEventListener(`scroll`,t,!0);let n=typeof ResizeObserver>`u`?null:new ResizeObserver(t);return n?.observe(e),()=>{window.removeEventListener(`resize`,t),window.removeEventListener(`scroll`,t,!0),n?.disconnect(),Ht(e)}},[T,r,i,a]),(0,z.useEffect)(()=>{if(!T)return;let e=e=>{e.key!==`Escape`||e.defaultPrevented||(e.preventDefault(),e.stopPropagation(),_.current=!0,E.current(!1))};return window.addEventListener(`keydown`,e,!0),()=>window.removeEventListener(`keydown`,e,!0)},[T]),!(0,z.isValidElement)(n))return(0,Q.jsx)(Q.Fragment,{children:n});let ee=n.props,A=(e,t)=>ee[e]?.(t),j=(e,t)=>n=>{A(e,n),n.defaultPrevented||t(n)},M=[ee[`aria-describedby`],T&&(S?t?p:null:f)].filter(Boolean).join(` `)||void 0,N=(0,z.cloneElement)(n,{ref:e=>{m.current=e;let t=ee.ref;typeof t==`function`?t(e):t&&(t.current=e)},"aria-describedby":M,onPointerEnter:j(`onPointerEnter`,e=>{e.pointerType!==`touch`&&O(!1)}),onPointerLeave:j(`onPointerLeave`,e=>{_.current=!1,e.pointerType!==`touch`&&k(!0)}),onPointerDown:j(`onPointerDown`,()=>{_.current=!0,k()}),onClick:j(`onClick`,()=>{_.current=!0,k()}),onFocus:j(`onFocus`,e=>{let t=!0;try{t=e.currentTarget.matches(`:focus-visible`)}catch{}t&&O(!0)}),onBlur:j(`onBlur`,()=>{_.current=!1,k()})});return(0,Q.jsxs)(Q.Fragment,{children:[N,T&&(0,Q.jsxs)(`span`,{ref:h,id:f,role:`tooltip`,className:[`ui-tipc`,u].filter(Boolean).join(` `),popover:`manual`,"data-side":r,"data-instant":b||void 0,onPointerEnter:()=>window.clearTimeout(g.current),onPointerLeave:()=>k(!0),children:[(0,Q.jsx)(`style`,{href:`ui-tooltip-clean`,precedence:`default`,children:Wt}),(0,Q.jsx)(`span`,{className:`ui-tipc__text`,dir:`auto`,children:e}),t&&(0,Q.jsx)(`kbd`,{className:`ui-tipc__keys`,id:p,children:t})]})]})}function Vt(e){`showPopover`in e&&!e.matches(`:popover-open`)&&e.showPopover()}function Ht(e){`hidePopover`in e&&e.isConnected&&e.matches(`:popover-open`)&&e.hidePopover()}function Ut(e,t,n,r,i){let a=t.getBoundingClientRect(),o=document.documentElement.clientWidth||window.innerWidth,s=window.innerHeight,c=e.offsetWidth,l=e.offsetHeight,u={bottom:s-a.bottom-i-8,top:a.top-i-8,right:o-a.right-i-8,left:a.left-i-8},d={top:`bottom`,bottom:`top`,left:`right`,right:`left`},f=n;u[f]<(f===`top`||f===`bottom`?l:c)&&u[d[f]]>u[f]&&(f=d[f]),(f===`left`||f===`right`)&&u[f]<c&&(f=u.top>=l||u.top>=u.bottom?`top`:`bottom`);let p=getComputedStyle(t).direction===`rtl`,m=(f===`top`||f===`bottom`)&&p&&r!==`center`?r===`start`?`end`:`start`:r,h,g;f===`top`||f===`bottom`?(h=f===`bottom`?a.bottom+i:a.top-i-l,g=m===`start`?a.left:m===`end`?a.right-c:a.left+a.width/2-c/2,g=Math.min(Math.max(8,g),o-8-c)):(g=f===`right`?a.right+i:a.left-i-c,h=m===`start`?a.top:m===`end`?a.bottom-l:a.top+a.height/2-l/2,h=Math.min(Math.max(8,h),Math.max(8,s-8-l))),e.style.top=`${Math.round(h)}px`,e.style.left=`${Math.round(g)}px`,e.dataset.side=f}var Wt=`
/* Colors and motion as variables – override them on .ui-tipc (see Theming in the docs) */
.ui-tipc {
  --ui-tipc-bg: rgba(24, 24, 27, 0.92);
  --ui-tipc-ink: #fcfcfc;
  --ui-tipc-muted: rgba(255, 255, 255, 0.6);
  --ui-tipc-shadow: 0 4px 12px -4px rgba(0, 0, 0, 0.24);
  --ui-tipc-ease: var(--aui-ease, cubic-bezier(0.22, 1, 0.36, 1));

  /* A small dark label in the top layer – it fits its text and wraps at 240px */
  position: fixed;
  inset: auto;
  z-index: 1001;
  display: flex;
  align-items: baseline;
  gap: 6px;
  box-sizing: border-box;
  width: max-content;
  max-width: min(240px, calc(100vw - 16px));
  margin: 0;
  padding: 4px 8px;
  border: 0;
  border-radius: var(--aui-radius, 6px);
  background: var(--ui-tipc-bg);
  -webkit-backdrop-filter: blur(8px);
  backdrop-filter: blur(8px);
  box-shadow: var(--ui-tipc-shadow);
  color: var(--ui-tipc-ink);
  font-family: var(--aui-font, "Inter", "InterVariable", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif);
  font-size: 12px;
  line-height: 16px;
  font-weight: 500;
  text-align: start;
  white-space: normal;
  overflow: visible;
  -webkit-font-smoothing: antialiased;
  animation: ui-tipc-in 140ms var(--ui-tipc-ease) both;
}
.ui-tipc::backdrop { display: none; }
.ui-tipc__text { min-width: 0; overflow-wrap: anywhere; }
/* The shortcut: quieter, never broken across lines */
.ui-tipc__keys {
  flex: none;
  margin: 0;
  font: inherit;
  font-feature-settings: "tnum";
  letter-spacing: 0.02em;
  color: var(--ui-tipc-muted);
  white-space: nowrap;
}

/* It drifts in 2px from the trigger's side; a neighbour in the skip-delay window shows at once */
.ui-tipc[data-side="bottom"] { animation-name: ui-tipc-in-down; }
.ui-tipc[data-side="left"] { animation-name: ui-tipc-in-left; }
.ui-tipc[data-side="right"] { animation-name: ui-tipc-in-right; }
.ui-tipc[data-instant] { animation: none; }
@keyframes ui-tipc-in { from { opacity: 0; transform: translateY(2px); } }
@keyframes ui-tipc-in-down { from { opacity: 0; transform: translateY(-2px); } }
@keyframes ui-tipc-in-left { from { opacity: 0; transform: translateX(2px); } }
@keyframes ui-tipc-in-right { from { opacity: 0; transform: translateX(-2px); } }

/* Touch screens (a tablet with a mouse or pen): a little larger type */
@media (pointer: coarse) {
  .ui-tipc { padding: 5px 9px; font-size: 13px; line-height: 18px; }
}

@media (prefers-reduced-motion: reduce) {
  .ui-tipc { animation: none; }
}

/* Dark mode: a light label – follows a .dark class or data-theme="dark" on any ancestor, e.g. <html> */
:where(.dark, [data-theme="dark"]) .ui-tipc {
  --ui-tipc-bg: rgba(250, 250, 250, 0.94);
  --ui-tipc-ink: #111113;
  --ui-tipc-muted: rgba(0, 0, 0, 0.5);
  --ui-tipc-shadow: 0 4px 12px -4px rgba(0, 0, 0, 0.6);
  color-scheme: dark;
}
`,Gt={asserted:`Learned`,corrected:`Corrected`,superseded:`Replaced`,retracted:`Forgotten`,suppressed:`Hidden`};function Kt({id:e,projectNames:t,replacedBy:n,replaces:r,chain:i,aeo:o,onClose:s,onSelect:c,onChanged:l}){let[u,d]=(0,z.useState)(0),f=_(t=>a.memory(e,t),`${e}:${u}`),p=(0,z.useRef)(null),m=f.data&&f.data.memory.memory_id===e?f.data:null;return(0,z.useEffect)(()=>{m&&p.current?.focus({preventScroll:!0})},[m?.memory.memory_id]),(0,Q.jsxs)(`aside`,{className:`panel`,"aria-label":`Memory details`,onKeyDown:e=>e.key===`Escape`&&s(),children:[(0,Q.jsxs)(`div`,{className:`panel__bar`,children:[(0,Q.jsx)(`span`,{className:`panel__eyebrow`,children:m?.memory.action?`Action`:o?`Fact or claim`:`Memory`}),(0,Q.jsx)(Bt,{content:`Close`,side:`left`,children:(0,Q.jsx)(`button`,{type:`button`,className:`icon-btn`,"aria-label":`Close details`,onClick:s,children:(0,Q.jsx)(h,{})})})]}),(0,Q.jsx)(Ft,{className:`panel__scroll`,fade:!0,"aria-label":`Memory details`,children:(0,Q.jsx)(`div`,{className:`panel__body`,children:f.error&&!m?(0,Q.jsx)(oe,{error:f.error,onRetry:f.reload}):m?(0,Q.jsx)(qt,{d:m,headingRef:p,projectNames:t,replacedBy:n,replaces:r,chain:i,aeo:o,onSelect:c,onChanged:()=>{d(e=>e+1),l()}}):(0,Q.jsx)(rn,{})})})]})}function qt({d:e,headingRef:t,projectNames:r,replacedBy:u,replaces:f,chain:p,aeo:m,onSelect:h,onChanged:g}){let _=e.memory,b=s(),w=ie(),E=ve(),D=!!m&&v(_),O=!!m&&c(_),k=O?_.speaker??n(_.app):null,A=O?m.cards.find(e=>v(e)&&_.message_id&&e.message_id===_.message_id&&e.status===`active`)??e.related.find(e=>v(e)):void 0,M=D&&_.message_id?m.cards.filter(e=>!v(e)&&e.message_id===_.message_id&&e.status===`active`):[],[ne,re]=(0,z.useState)(!1),[oe,se]=(0,z.useState)(_.statement),[le,ue]=(0,z.useState)(!1),[de,pe]=(0,z.useState)(null),me=w.canEdit&&(_.status===`active`||_.status===`pending`),he=u?e.related.find(e=>e.memory_id===u)??p.find(e=>e.memory_id===u):void 0,L=e.related.filter(e=>f.includes(e.memory_id)),ge=e.related.filter(e=>e.memory_id!==u&&!f.includes(e.memory_id)),_e=async()=>{let e=oe.trim();if(!e)pe(`Write what is true now.`);else if(e===_.statement)re(!1);else{ue(!0),pe(null);try{let t=await a.correct(_.memory_id,e);if(!t.ok){pe(t.error);return}re(!1),b(`Corrected. The old wording stays in its history.`),g()}catch(e){pe(e.message)}finally{ue(!1)}}};return _.action?(0,Q.jsx)($t,{d:e,headingRef:t,projectNames:r}):(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(`div`,{className:`panel__chips`,children:[D?(0,Q.jsx)(I,{}):O?(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(N,{verdict:_.verdict}),(0,Q.jsx)(F,{app:_.app,label:k,size:`md`})]}):(0,Q.jsx)(fe,{kind:_.kind,size:`md`}),(0,Q.jsx)(ce,{status:_.status}),_.revision>1&&(0,Q.jsxs)(`span`,{className:`panel__rev`,children:[`Revision `,_.revision]})]}),m&&(0,Q.jsx)(`p`,{className:`panel__lead`,children:O?`What ${k} says about ${E.brand}`:`${E.brand}'s fact`}),(0,Q.jsx)(`h2`,{className:`panel__statement`,ref:t,tabIndex:-1,children:_.statement}),he&&(0,Q.jsxs)(`button`,{type:`button`,className:`replaced-by`,onClick:()=>h(he.memory_id),children:[(0,Q.jsxs)(`span`,{className:`replaced-by__label`,children:[(0,Q.jsx)(P,{}),` Replaced by`]}),(0,Q.jsx)(`span`,{className:`replaced-by__text`,children:he.statement}),(0,Q.jsx)(x,{})]}),(0,Q.jsxs)(`dl`,{className:`facts`,children:[(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:`Confidence`}),(0,Q.jsx)(`dd`,{children:(0,Q.jsxs)(`span`,{className:`conf`,children:[(0,Q.jsx)(`span`,{className:`conf__track`,"aria-hidden":`true`,children:(0,Q.jsx)(`span`,{className:`conf__bar`,style:{width:`${Math.round(_.confidence*100)}%`}})}),Math.round(_.confidence*100),`%`]})})]}),m?(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:`Source`}),(0,Q.jsx)(`dd`,{children:O?`${k}'s answer`:y(_.source_class,l)})]}):(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:`Says`}),(0,Q.jsx)(`dd`,{children:y(_.modality,o)})]}),(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:`Source`}),(0,Q.jsx)(`dd`,{children:y(_.trust,d)})]})]}),(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:m?`Campaign`:`Applies to`}),(0,Q.jsx)(`dd`,{className:`facts__tags`,children:_.project_ids.length===0?(0,Q.jsx)(j,{id:null,none:E.everywhere}):_.project_ids.map(e=>(0,Q.jsx)(j,{id:e,name:r[e]},e))})]}),(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:O?`Said since`:`True since`}),(0,Q.jsxs)(`dd`,{children:[i(_.valid_from),_.valid_to?(0,Q.jsxs)(Q.Fragment,{children:[` until `,i(_.valid_to)]}):null]})]}),!m&&(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:`First seen in`}),(0,Q.jsx)(`dd`,{children:_.app?(0,Q.jsx)(F,{app:_.app}):`—`})]})]}),me&&(0,Q.jsxs)(`div`,{className:`panel__actions`,children:[!O&&(0,Q.jsx)(be,{open:ne,onOpenChange:e=>{re(e),e&&(se(_.statement),pe(null))},trigger:(0,Q.jsx)(R,{variant:`secondary`,size:`sm`,icon:(0,Q.jsx)(ae,{}),children:`Correct`}),title:`Correct this memory`,description:`Write what is true now. The old wording is kept in the history, and agents get the new one from their next session.`,footer:(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(R,{variant:`secondary`,onClick:()=>re(!1),children:`Cancel`}),(0,Q.jsx)(R,{loading:le,onClick:_e,children:`Save correction`})]}),children:(0,Q.jsx)(`form`,{onSubmit:e=>{e.preventDefault(),_e()},children:(0,Q.jsx)(Se,{label:m?`Fact`:`Memory`,value:oe,onChange:e=>se(e.target.value),error:de??void 0,maxLength:600,"data-autofocus":!0})})}),(0,Q.jsx)(xe,{trigger:(0,Q.jsx)(R,{variant:`destructive`,size:`sm`,icon:(0,Q.jsx)(C,{}),children:`Forget`}),title:O?`Forget this claim?`:m?`Forget this fact?`:`Forget this memory?`,description:O?`It stops counting toward ${k}'s results. The answer it came from stays, so you can see what was forgotten and when.`:`Agents stop getting it straight away. Its history and evidence stay in the store, so you can see what was forgotten and when.`,confirmLabel:`Forget`,cancelLabel:`Keep it`,danger:!0,onConfirm:async()=>{let e=await a.forget(_.memory_id);if(!e.ok)throw b(e.error,`error`),Error(e.error);b(m?`Forgotten.`:`Forgotten. Agents won't get it any more.`),g()}})]}),O&&(0,Q.jsxs)(`section`,{className:`panel__section`,"aria-labelledby":`cmp-h`,children:[(0,Q.jsxs)(`h3`,{id:`cmp-h`,className:`panel__h`,children:[(0,Q.jsx)(te,{}),` Compared with`]}),A?(0,Q.jsxs)(`button`,{type:`button`,className:`truth-card`,onClick:()=>h(A.memory_id),children:[(0,Q.jsxs)(`span`,{className:`truth-card__top`,children:[(0,Q.jsx)(I,{}),(0,Q.jsxs)(`span`,{className:`truth-card__since`,children:[`since `,i(A.valid_from)]})]}),(0,Q.jsx)(`span`,{className:`truth-card__text`,children:A.statement}),(0,Q.jsx)(`span`,{className:`truth-card__verdict`,children:en(_.verdict??null,k??`This engine`)})]}):(0,Q.jsx)(`p`,{className:`muted`,children:`No campaign message covers this claim, so it has no verdict.`})]}),D&&(0,Q.jsxs)(`section`,{className:`panel__section`,"aria-labelledby":`eng-h`,children:[(0,Q.jsxs)(`h3`,{id:`eng-h`,className:`panel__h`,children:[(0,Q.jsx)(T,{}),` What engines say `,(0,Q.jsx)(`span`,{className:`panel__count`,children:M.length})]}),M.length===0?(0,Q.jsx)(`p`,{className:`muted`,children:`No engine has said anything about this yet.`}):(0,Q.jsx)(`ul`,{className:`related`,children:M.map(e=>(0,Q.jsx)(`li`,{children:(0,Q.jsxs)(`button`,{type:`button`,className:`related__row related__row--claim`,onClick:()=>h(e.memory_id),children:[(0,Q.jsx)(S,{verdict:e.verdict}),(0,Q.jsx)(`span`,{className:`related__engine`,children:e.speaker??n(e.app)}),(0,Q.jsx)(`span`,{className:`related__text`,children:e.statement})]})},e.memory_id))})]}),(0,Q.jsxs)(`section`,{className:`panel__section`,"aria-labelledby":`hist-h`,children:[(0,Q.jsxs)(`h3`,{id:`hist-h`,className:`panel__h`,children:[(0,Q.jsx)(P,{}),` `,O?`How ${k}'s answer changed`:`History`,p.length>1&&(0,Q.jsxs)(`span`,{className:`panel__count`,children:[p.length,` versions`]})]}),(0,Q.jsx)(Xt,{entries:Jt(_,e.versions,p,O?`claim`:D?`truth`:`memory`),onSelect:h})]}),(0,Q.jsxs)(`section`,{className:`panel__section`,"aria-labelledby":`ev-h`,children:[(0,Q.jsxs)(`h3`,{id:`ev-h`,className:`panel__h`,children:[(0,Q.jsx)(ee,{}),` `,O?`From the answer`:`Evidence`,` `,(0,Q.jsx)(`span`,{className:`panel__count`,children:e.evidence.length})]}),e.evidence.length===0?(0,Q.jsx)(`p`,{className:`muted`,children:`No quote stored for this memory.`}):(0,Q.jsx)(`ul`,{className:`quotes`,children:e.evidence.map(e=>(0,Q.jsx)(Zt,{e,projectNames:r,engine:k,prompt:e.session_id?m?.sessionById.get(e.session_id)?.title:void 0},e.evidence_id))})]}),(L.length>0||ge.length>0)&&(0,Q.jsxs)(`section`,{className:`panel__section`,"aria-labelledby":`rel-h`,children:[(0,Q.jsxs)(`h3`,{id:`rel-h`,className:`panel__h`,children:[(0,Q.jsx)(T,{}),` Related`]}),(0,Q.jsx)(`ul`,{className:`related`,children:[...L,...ge].map(e=>(0,Q.jsx)(nn,{card:e,note:f.includes(e.memory_id)?`Replaced by this`:null,onSelect:h,aeo:!!m},e.memory_id))})]}),(0,Q.jsxs)(`p`,{className:`panel__id`,children:[(0,Q.jsx)(`code`,{children:_.memory_id}),_.session_id&&(0,Q.jsxs)(Q.Fragment,{children:[` `,`· session `,(0,Q.jsxs)(`code`,{title:_.session_id,children:[_.session_id.slice(0,13),`…`]})]})]})]})}function Jt(e,t,n,r=`memory`){let a=e=>r===`claim`&&e===`asserted`?`Said`:r===`truth`&&e===`asserted`?`Set`:r===`truth`&&e===`corrected`?`Updated`:r===`action`&&e===`asserted`?`Started`:r===`action`?`Update`:Gt[e],o=t.map((n,r)=>({key:n.version_id,label:a(n.change),change:n.change,at:n.recorded_at,statement:n.statement,reason:n.reason,validFrom:n.valid_from,validTo:n.valid_to,current:r===t.length-1&&e.status===`active`})),s=n.findIndex(t=>t.memory_id===e.memory_id);if(s<0||n.length<2)return o;let c=n.slice(0,s).map(e=>({key:e.memory_id,label:r===`claim`?`Said before`:`Earlier`,change:`earlier`,at:e.valid_from??``,statement:e.statement,reason:e.valid_to?`Replaced on ${i(e.valid_to)}`:null,validFrom:e.valid_from,validTo:e.valid_to,memoryId:e.memory_id,current:!1})),l=n.slice(s+1).map((e,t,n)=>({key:e.memory_id,label:`Replaced by`,change:`later`,at:e.valid_from??``,statement:e.statement,reason:null,validFrom:e.valid_from,validTo:e.valid_to,memoryId:e.memory_id,current:t===n.length-1&&e.status===`active`}));return[...c,...o,...l]}function Yt(e,t){let n=new Set(e.toLowerCase().split(/\W+/).filter(Boolean)),r=t.toLowerCase().split(/\W+/).filter(Boolean);return!n.size||!r.length?!1:r.filter(e=>n.has(e)).length/Math.max(n.size,r.length)>=.4}function Xt({entries:e,onSelect:t}){return(0,Q.jsx)(`ol`,{className:`timeline`,children:e.map((n,r)=>{let a=r>0?e[r-1]:null,o=a&&a.statement!==n.statement&&Yt(a.statement,n.statement),s=n.change===`earlier`||n.change===`superseded`||n.change===`retracted`,c=o?Pt(a.statement,n.statement).map((e,t)=>e.type===`same`?(0,Q.jsx)(`span`,{children:e.text},t):e.type===`added`?(0,Q.jsx)(`ins`,{children:e.text},t):(0,Q.jsx)(`del`,{children:e.text},t)):s?(0,Q.jsx)(`span`,{className:`is-struck`,children:n.statement}):n.statement;return(0,Q.jsxs)(`li`,{className:`timeline__item timeline__item--${n.change}${n.current?` is-current`:``}${n.memoryId?` is-other`:``}`,children:[(0,Q.jsx)(`span`,{className:`timeline__dot`,"aria-hidden":`true`}),(0,Q.jsxs)(`div`,{className:`timeline__head`,children:[(0,Q.jsx)(`span`,{className:`timeline__what`,children:n.label}),n.at&&(0,Q.jsx)(`time`,{dateTime:n.at,title:m(n.at),children:i(n.at)})]}),n.memoryId?(0,Q.jsx)(`button`,{type:`button`,className:`timeline__text timeline__link`,onClick:()=>t(n.memoryId),children:c}):(0,Q.jsx)(`p`,{className:`timeline__text`,children:c}),n.reason&&(0,Q.jsx)(`p`,{className:`timeline__reason`,children:n.reason}),(n.validFrom||n.validTo)&&(0,Q.jsxs)(`p`,{className:`timeline__valid`,children:[n.validFrom?`True from ${i(n.validFrom)}`:`True`,n.validTo?` to ${i(n.validTo)}`:n.current?` · current`:``]})]},n.key)})})}function Zt({e,projectNames:t,engine:n,prompt:r}){let a=e.span&&e.span[0]>=0&&e.span[1]<=e.excerpt.length&&e.span[1]>e.span[0]?e.span:null;return(0,Q.jsxs)(`li`,{className:`quote`,children:[(0,Q.jsx)(`blockquote`,{className:`quote__text`,children:a?(0,Q.jsxs)(Q.Fragment,{children:[e.excerpt.slice(0,a[0]),(0,Q.jsx)(`mark`,{children:e.excerpt.slice(a[0],a[1])}),e.excerpt.slice(a[1])]}):e.excerpt}),(0,Q.jsxs)(`div`,{className:`quote__meta`,children:[(0,Q.jsx)(`span`,{className:`quote__who`,children:n??tn(e.speaker)}),r?(0,Q.jsxs)(`span`,{className:`quote__prompt`,children:[`asked “`,r,`”`]}):(0,Q.jsx)(`span`,{children:y(e.source_class,l)}),e.project_id&&(0,Q.jsx)(j,{id:e.project_id,name:t[e.project_id]}),!n&&(0,Q.jsx)(F,{app:e.app}),(0,Q.jsx)(`time`,{dateTime:e.occurred_at,children:i(e.occurred_at)})]})]})}var Qt={open:`Open`,planned:`Planned`,done:`Done`,declined:`Declined`};function $t({d:e,headingRef:t,projectNames:n}){let r=e.memory,a=r.action,o=(e,t)=>{try{return t?new Intl.NumberFormat(`en`,{style:`currency`,currency:t,maximumFractionDigits:0}).format(e):String(e)}catch{return String(e)}};return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(`div`,{className:`panel__chips`,children:[(0,Q.jsx)(le,{tone:`info`,children:`Action`}),(0,Q.jsx)(le,{tone:a.status===`done`?`success`:a.status===`planned`?`warning`:`neutral`,children:Qt[a.status]??a.status}),(0,Q.jsx)(`span`,{className:`panel__rev`,children:a.live_at?`Live since ${i(a.live_at)}`:`Not live yet`})]}),(0,Q.jsx)(`h2`,{className:`panel__statement`,ref:t,tabIndex:-1,children:a.title}),(0,Q.jsx)(`div`,{className:`panel__actions`,children:(0,Q.jsx)(R,{variant:`secondary`,size:`sm`,icon:(0,Q.jsx)(x,{}),onClick:()=>L(`actions`,{action:a.id}),children:`Open in Actions`})}),(0,Q.jsxs)(`dl`,{className:`facts`,children:[(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:`Recorded by`}),(0,Q.jsx)(`dd`,{children:r.speaker??`Host app`})]}),(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:`Hub`}),(0,Q.jsx)(`dd`,{className:`facts__tags`,children:r.project_ids.map(e=>(0,Q.jsx)(j,{id:e,name:n[e]??(e.startsWith(`topic-`)?e.slice(6).replace(/-/g,` `):e)},e))})]})]}),(0,Q.jsxs)(`section`,{className:`panel__section`,"aria-labelledby":`out-h`,children:[(0,Q.jsxs)(`h3`,{id:`out-h`,className:`panel__h`,children:[`Results by engine `,(0,Q.jsx)(`span`,{className:`panel__count`,children:a.outcomes.length})]}),a.outcomes.length===0?(0,Q.jsx)(`p`,{className:`muted`,children:`No readings yet. Each engine is read once the change is live and its lag window has passed.`}):(0,Q.jsx)(`div`,{className:`outcomes`,children:a.outcomes.map(e=>(0,Q.jsx)(w,{e},e.engine))})]}),a.value&&(0,Q.jsxs)(`section`,{className:`panel__section`,"aria-labelledby":`val-h`,children:[(0,Q.jsxs)(`h3`,{id:`val-h`,className:`panel__h`,children:[`On the live page `,(0,Q.jsx)(`span`,{className:`panel__count`,children:`tracked AI visits, a floor`})]}),(0,Q.jsxs)(`dl`,{className:`before-after`,children:[(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:`AI visits`}),(0,Q.jsxs)(`dd`,{children:[(0,Q.jsx)(`span`,{className:`muted`,children:a.value.visits.before}),` → `,(0,Q.jsx)(`strong`,{children:a.value.visits.after})]})]}),(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:`Conversions`}),(0,Q.jsxs)(`dd`,{children:[(0,Q.jsx)(`span`,{className:`muted`,children:a.value.conversions.before}),` → `,(0,Q.jsx)(`strong`,{children:a.value.conversions.after})]})]}),(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`dt`,{children:`Revenue`}),(0,Q.jsxs)(`dd`,{children:[(0,Q.jsx)(`span`,{className:`muted`,children:o(a.value.revenue.before,a.value.revenue.currency)}),` →`,` `,(0,Q.jsx)(`strong`,{children:o(a.value.revenue.after,a.value.revenue.currency)})]})]})]})]}),(0,Q.jsxs)(`section`,{className:`panel__section`,"aria-labelledby":`prog-h`,children:[(0,Q.jsxs)(`h3`,{id:`prog-h`,className:`panel__h`,children:[(0,Q.jsx)(P,{}),` Progress `,(0,Q.jsxs)(`span`,{className:`panel__count`,children:[e.versions.length,` `,e.versions.length===1?`entry`:`entries`]})]}),(0,Q.jsx)(Xt,{entries:Jt(r,e.versions,[],`action`),onSelect:()=>{}})]}),(0,Q.jsxs)(`p`,{className:`panel__id`,children:[(0,Q.jsx)(`code`,{children:r.memory_id}),` · action `,(0,Q.jsx)(`code`,{children:a.id})]})]})}function en(e,t){return e===`current`?`${t} matches it.`:e===`outdated`?`${t} still repeats an older version of it.`:e===`wrong`?`${t} contradicts it.`:`Not compared yet.`}function tn(e){let t=(e??``).toLowerCase();return!t||t===`you`||t===`owner`||t===`user`?`You`:t===`assistant`||t===`agent`?`Assistant`:e}function nn({card:e,note:t,onSelect:n,aeo:r}){return(0,Q.jsx)(`li`,{children:(0,Q.jsxs)(`button`,{type:`button`,className:`related__row`,onClick:()=>n(e.memory_id),children:[r?v(e)?(0,Q.jsx)(te,{}):(0,Q.jsx)(S,{verdict:e.verdict}):(0,Q.jsx)(k,{kind:e.kind}),(0,Q.jsx)(`span`,{className:`related__text${e.status===`superseded`?` is-struck`:``}`,children:e.statement}),t?(0,Q.jsx)(`span`,{className:`related__note`,children:t}):e.status===`active`?null:(0,Q.jsx)(ce,{status:e.status})]})})}function rn(){return(0,Q.jsx)(_e,{label:`Loading memory`,children:(0,Q.jsxs)(`div`,{style:{display:`grid`,gap:14},children:[(0,Q.jsx)(E,{width:160,height:18}),(0,Q.jsx)(E,{width:`92%`,height:20}),(0,Q.jsx)(E,{width:`70%`,height:20}),(0,Q.jsx)(`div`,{style:{height:8}}),[0,1,2,3].map(e=>(0,Q.jsx)(E,{width:`${80-e*8}%`,height:12},e)),(0,Q.jsx)(`div`,{style:{height:8}}),(0,Q.jsx)(E,{height:86,radius:10}),(0,Q.jsx)(E,{height:86,radius:10})]})})}var an=4;function on({groups:e,value:t,defaultValue:n={},onChange:r,defaultOpen:i,title:a=`Filters`,hints:o=!0,className:s}){let c=(Array.isArray(e)?e:[]).filter(e=>!!e&&typeof e==`object`).map(e=>({...e,label:String(e.label??``),options:(Array.isArray(e.options)?e.options:[]).filter(e=>!!e&&typeof e==`object`).map(e=>({...e,label:String(e.label??``)}))})),l=(0,z.useId)(),[u,d]=(0,z.useState)(n),f=t??u,[p,m]=(0,z.useState)(()=>new Set(i??c.slice(0,1).map(e=>e.id))),[h,g]=(0,z.useState)(null),_=(0,z.useRef)(null),v=(0,z.useRef)(null),y=sn(v),b=(0,z.useRef)(null),[x,S]=(0,z.useState)(1/0),C=e=>{t===void 0&&d(e),r?.(e)},w=e=>Array.isArray(f[e])?f[e]:[],T=(e,t)=>w(e).includes(t),E=(e,t)=>{let n=w(e);C({...f,[e]:n.includes(t)?n.filter(e=>e!==t):[...n,t]})},D=e=>m(t=>{let n=new Set(t);return n.has(e)?n.delete(e):n.add(e),n}),O=new Set,k=c.flatMap(e=>e.options.filter(t=>T(e.id,t.id)&&!O.has(`${e.id}\u0000${t.id}`)&&!!O.add(`${e.id}\u0000${t.id}`)).map(t=>({group:e,option:t,label:`${e.chipPrefix??``}${t.label}`}))),ee=k.map(e=>`${e.group.id}:${e.option.id}:${e.label}`).join(`|`);(0,z.useLayoutEffect)(()=>{let e=v.current,t=b.current;if(!e||!t)return;let n=()=>{let n=[...t.children].map(e=>e.offsetWidth+an),r=n.pop()??0,i=getComputedStyle(e),a=e.clientWidth-parseFloat(i.paddingLeft)-parseFloat(i.paddingRight)+an,o=0,s=0;for(;s<n.length;s++){let e=s+1<n.length?r:0;if(o+n[s]+e>a)break;o+=n[s]}S(s)};n();let r=new ResizeObserver(n);return r.observe(e),()=>r.disconnect()},[ee]);let A=k.slice(0,x),j=k.slice(x),M=c.flatMap((e,t)=>[{kind:`group`,group:e,gi:t},...p.has(e.id)?e.options.map((n,r)=>({kind:`option`,group:e,option:n,gi:t,oi:r})):[]]),N=e=>e.kind===`group`?`g:${e.gi}`:`o:${e.gi}:${e.oi}`,te=e=>{g(e),_.current?.querySelector(`[data-key="${CSS.escape(e)}"]`)?.focus()};return(0,Q.jsxs)(`div`,{className:[`ui-fmc`,s].filter(Boolean).join(` `),children:[(0,Q.jsx)(`style`,{href:`ui-filter-menu-clean`,precedence:`default`,children:cn}),(0,Q.jsxs)(`div`,{className:`ui-fmc__head`,children:[(0,Q.jsx)(`span`,{className:`ui-fmc__title`,dir:`auto`,title:a,children:a}),(0,Q.jsx)(`button`,{type:`button`,className:`ui-fmc__clear`,disabled:k.length===0,onClick:()=>C({}),children:`Clear all`})]}),(0,Q.jsx)(`div`,{className:`ui-fmc__chips-outer`,ref:y,children:(0,Q.jsxs)(`div`,{className:`ui-fmc__chips`,ref:v,"data-empty":k.length===0||void 0,"aria-live":`polite`,children:[(0,Q.jsxs)(`div`,{className:`ui-fmc__measure`,ref:b,"aria-hidden":`true`,children:[k.map((e,t)=>(0,Q.jsxs)(`span`,{className:`ui-fmc__chip`,children:[(0,Q.jsx)(`span`,{className:`ui-fmc__chip-label`,children:e.label}),(0,Q.jsx)(`span`,{className:`ui-fmc__chip-x`})]},t)),(0,Q.jsx)(`span`,{className:`ui-fmc__chip ui-fmc__more`,children:`+99`})]}),A.map((e,t)=>(0,Q.jsxs)(`span`,{className:`ui-fmc__chip`,children:[(0,Q.jsx)(`span`,{className:`ui-fmc__chip-label`,dir:`auto`,title:e.label,children:e.label}),(0,Q.jsx)(`button`,{type:`button`,className:`ui-fmc__chip-x`,"aria-label":`Remove ${e.label}`,onClick:()=>E(e.group.id,e.option.id),children:(0,Q.jsx)(`svg`,{viewBox:`0 0 16 16`,"aria-hidden":`true`,children:(0,Q.jsx)(`path`,{d:`M4.5 4.5l7 7M11.5 4.5l-7 7`})})})]},t)),j.length>0&&(0,Q.jsx)(`span`,{className:`ui-fmc__chip ui-fmc__more`,title:j.map(e=>e.label).join(`, `),"aria-label":`${j.length} more: ${j.map(e=>e.label).join(`, `)}`,children:(0,Q.jsxs)(`span`,{className:`ui-fmc__roll`,children:[`+`,j.length]},j.length)})]})}),(0,Q.jsx)(`div`,{className:`ui-fmc__groups`,ref:_,onKeyDown:e=>{let t=M.findIndex(e=>N(e)===h),n=M[t];if(e.key===`ArrowDown`||e.key===`ArrowUp`){e.preventDefault();let n=M[Math.max(0,Math.min(M.length-1,t+(e.key===`ArrowDown`?1:-1)))]??M[0];te(N(n))}else if(e.key===`Home`||e.key===`End`)e.preventDefault(),te(N(M[e.key===`Home`?0:M.length-1]));else if(n&&(e.key===`ArrowRight`||e.key===`ArrowLeft`)){e.preventDefault();let t=n.group.id;e.key===`ArrowRight`&&!p.has(t)&&D(t),e.key===`ArrowLeft`&&(p.has(t)&&D(t),te(`g:${n.gi}`))}else n&&(e.key===`Enter`||e.key===` `)&&(e.preventDefault(),n.kind===`group`?D(n.group.id):E(n.group.id,n.option.id))},children:c.map((e,t)=>{let n=p.has(e.id),r=new Set(w(e.id).filter(t=>e.options.some(e=>e.id===t))).size,i=`g:${t}`;return(0,Q.jsxs)(`section`,{className:`ui-fmc__group`,"data-open":n?``:void 0,children:[(0,Q.jsxs)(`button`,{type:`button`,className:`ui-fmc__group-head`,"data-key":i,tabIndex:h===i||h===null&&t===0?0:-1,"aria-expanded":n,"aria-controls":`${l}-${t}`,onFocus:()=>g(i),onClick:()=>D(e.id),children:[(0,Q.jsx)(`svg`,{className:`ui-fmc__chevron`,viewBox:`0 0 16 16`,"aria-hidden":`true`,children:(0,Q.jsx)(`path`,{d:`M4.5 6.25 8 9.75l3.5-3.5`})}),(0,Q.jsx)(`span`,{className:`ui-fmc__group-label`,dir:`auto`,title:e.label,children:e.label}),(0,Q.jsx)(`span`,{className:`ui-fmc__group-count`,children:e.options.length.toLocaleString(`en-US`)}),(0,Q.jsx)(`span`,{className:`ui-fmc__group-picked`,"aria-live":`polite`,children:r>0&&(0,Q.jsx)(`span`,{className:`ui-fmc__roll`,children:`${r} filter${r===1?``:`s`}`},r)})]}),(0,Q.jsx)(`div`,{className:`ui-fmc__panel`,id:`${l}-${t}`,role:`group`,"aria-label":e.label,children:(0,Q.jsx)(`div`,{className:`ui-fmc__panel-inner`,children:e.options.map((r,i)=>{let a=`o:${t}:${i}`,o=T(e.id,r.id);return(0,Q.jsxs)(`button`,{type:`button`,role:`checkbox`,"aria-checked":o,className:`ui-fmc__option`,"data-key":a,tabIndex:n&&h===a?0:-1,onFocus:()=>g(a),onClick:()=>E(e.id,r.id),children:[(0,Q.jsx)(`span`,{className:`ui-fmc__box`,"aria-hidden":`true`,children:(0,Q.jsx)(`svg`,{viewBox:`0 0 16 16`,children:(0,Q.jsx)(`path`,{d:`m4.25 8.25 2.5 2.5 5-5.5`})})}),(0,Q.jsx)(`span`,{className:`ui-fmc__option-label`,dir:`auto`,title:r.label,children:r.label})]},`${r.id}#${i}`)})})})]},`${e.id}#${t}`)})}),o&&(0,Q.jsxs)(`div`,{className:`ui-fmc__hints`,"aria-hidden":`true`,children:[(0,Q.jsxs)(`span`,{className:`ui-fmc__hint`,children:[(0,Q.jsx)(`kbd`,{children:`↑`}),(0,Q.jsx)(`kbd`,{children:`↓`}),(0,Q.jsx)(`span`,{children:`to navigate`})]}),(0,Q.jsxs)(`span`,{className:`ui-fmc__hint`,children:[(0,Q.jsx)(`kbd`,{children:`↵`}),(0,Q.jsx)(`span`,{children:`to select`})]})]})]})}function sn(e){let t=(0,z.useRef)(null);return(0,z.useLayoutEffect)(()=>{let n=t.current,r=e.current;if(!n||!r)return;let i=()=>{n.style.height=`${r.offsetHeight}px`};i();let a=new ResizeObserver(i);a.observe(r);let o=requestAnimationFrame(()=>n.setAttribute(`data-smooth`,``));return()=>{a.disconnect(),cancelAnimationFrame(o)}},[e]),t}var cn=`
/* Colors and motion as variables – override them on .ui-fmc */
.ui-fmc {
  --ui-fmc-card: #ffffff;
  --ui-fmc-ink: var(--aui-ink, rgba(0, 0, 0, 0.88));
  --ui-fmc-strong: var(--aui-ink, #000000);
  --ui-fmc-text: var(--aui-muted, rgba(0, 0, 0, 0.61));
  --ui-fmc-muted: var(--aui-muted, rgba(0, 0, 0, 0.45));
  --ui-fmc-faint: var(--aui-placeholder, rgba(0, 0, 0, 0.27));
  --ui-fmc-icon: var(--aui-muted, rgba(0, 0, 0, 0.447));
  --ui-fmc-line: var(--aui-border, rgba(0, 0, 0, 0.06));
  --ui-fmc-fill: rgba(0, 0, 0, 0.06);
  --ui-fmc-fill-strong: rgba(0, 0, 0, 0.1);
  --ui-fmc-wash: var(--aui-subtle, rgba(0, 0, 0, 0.03));
  --ui-fmc-box-ring: var(--aui-border-strong, rgba(0, 0, 0, 0.22));
  --ui-fmc-accent: rgba(0, 96, 226, 0.765);
  --ui-fmc-check: #ffffff;
  --ui-fmc-focus: var(--aui-focus, rgba(0, 96, 226, 0.7));
  /* Strokes are shadows: a 0.5px hairline plus a soft lift */
  --ui-fmc-shadow: 0 0 0 0.5px rgba(0, 0, 0, 0.06), 0 1px 1px -1px rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.05);
  --ui-fmc-ease: var(--aui-ease, cubic-bezier(0.22, 1, 0.36, 1));
  --ui-fmc-spring: cubic-bezier(0.34, 1.56, 0.64, 1);
  box-sizing: border-box;
  width: 100%;
  max-width: 400px;
  container-type: inline-size;
  overflow: hidden;
  border-radius: var(--aui-radius-lg, 10px);
  background: var(--aui-surface, var(--ui-fmc-card));
  box-shadow: var(--aui-shadow-card, var(--ui-fmc-shadow));
  font-family: var(--aui-font, "Inter", "InterVariable", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif);
  font-size: 13px;
  line-height: 20px;
  font-weight: 400;
  color: var(--ui-fmc-ink);
  -webkit-font-smoothing: antialiased;
}
.ui-fmc *, .ui-fmc *::before, .ui-fmc *::after { box-sizing: border-box; }
:where(.ui-fmc) button { margin: 0; padding: 0; border: 0; background: none; font: inherit; color: inherit; text-align: left; cursor: pointer; -webkit-tap-highlight-color: transparent; }
:where(.ui-fmc) svg { display: block; flex: none; }
.ui-fmc button:focus-visible { outline: 2px solid var(--ui-fmc-focus); outline-offset: 2px; }

/* ---------- Header ---------- */

.ui-fmc__head { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 10px 8px 16px; }
.ui-fmc__title { min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; text-align: start; font-size: 15px; line-height: 24px; font-weight: 500; color: var(--ui-fmc-strong); }
/* Clear all: a quiet ghost button */
.ui-fmc__clear {
  flex: none;
  height: 28px;
  padding: 0 8px !important;
  border-radius: calc(var(--aui-radius-sm, 5px) + 1px);
  font-size: 13px;
  font-weight: 500;
  color: var(--ui-fmc-text);
  transition: color 160ms ease, background-color 160ms ease;
}
.ui-fmc__clear:hover:not(:disabled) { background: var(--ui-fmc-wash); color: var(--ui-fmc-ink); }
.ui-fmc__clear:disabled { color: var(--ui-fmc-faint); cursor: default; }

/* ---------- Chips: one line, the rest go into "+N" ---------- */

.ui-fmc__chips-outer { overflow: hidden; }
.ui-fmc__chips-outer[data-smooth] { transition: height 320ms var(--ui-fmc-ease); }
.ui-fmc__chips { position: relative; display: flex; flex-wrap: nowrap; gap: 4px; padding: 0 16px 12px; overflow: hidden; }
.ui-fmc__chips[data-empty] { padding-bottom: 0; }
.ui-fmc__measure { position: absolute; top: 0; left: 0; display: flex; gap: 4px; width: max-content; visibility: hidden; pointer-events: none; }
.ui-fmc__chip {
  display: inline-flex;
  flex: none;
  align-items: center;
  gap: 2px;
  height: 24px;
  padding: 0 3px 0 8px;
  border-radius: calc(var(--aui-radius-sm, 5px) + 1px);
  background: var(--aui-subtle, var(--ui-fmc-fill));
  font-size: 12px;
  line-height: 16px;
  font-weight: 500;
  color: var(--ui-fmc-ink);
  white-space: nowrap;
  animation: ui-fmc-chip-in 260ms var(--ui-fmc-ease) both;
}
.ui-fmc__chip-label { min-width: 0; max-width: 180px; overflow: hidden; text-overflow: ellipsis; }
.ui-fmc__chip-x {
  display: grid;
  place-items: center;
  flex: none;
  width: 18px;
  height: 18px;
  border-radius: calc(var(--aui-radius-sm, 5px) - 1px);
  color: var(--ui-fmc-icon);
  transition: background-color 140ms ease, color 140ms ease;
}
.ui-fmc__chip-x:hover { background: var(--ui-fmc-fill); color: var(--ui-fmc-ink); }
.ui-fmc__chip-x svg { width: 12px; height: 12px; fill: none; stroke: currentColor; stroke-width: 1.4; stroke-linecap: round; }
.ui-fmc__more { padding: 0 8px; color: var(--ui-fmc-text); font-variant-numeric: tabular-nums; cursor: default; }
.ui-fmc__roll { display: inline-block; animation: ui-fmc-roll 300ms var(--ui-fmc-ease) both; }

/* ---------- Groups ---------- */

.ui-fmc__groups { display: grid; grid-template-columns: minmax(0, 1fr); padding: 4px; border-top: 0.5px solid var(--ui-fmc-line); }
.ui-fmc__group-head {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  height: 32px;
  padding: 0 8px !important;
  border-radius: calc(var(--aui-radius-sm, 5px) + 1px);
  /* Hover comes in crisp and fades out when the pointer moves on */
  transition: background-color 140ms ease;
}
.ui-fmc__group-head:hover { background: var(--ui-fmc-wash); transition-duration: 90ms; }
.ui-fmc__group-head:focus-visible, .ui-fmc__option:focus-visible { outline-offset: -2px; }
.ui-fmc__chevron {
  width: 16px;
  height: 16px;
  fill: none;
  stroke: var(--ui-fmc-icon);
  stroke-width: 1.1;
  stroke-linecap: round;
  stroke-linejoin: round;
  transform: rotate(-90deg);
  transition: transform 260ms var(--ui-fmc-ease);
}
.ui-fmc__group[data-open] .ui-fmc__chevron { transform: none; }
.ui-fmc__group-label { min-width: 0; overflow: hidden; text-overflow: ellipsis; text-align: start; font-weight: 500; color: var(--ui-fmc-ink); white-space: nowrap; }
.ui-fmc__group-count { flex: none; font-size: 12px; line-height: 16px; color: var(--ui-fmc-faint); font-variant-numeric: tabular-nums; }
.ui-fmc__group-picked { display: inline-flex; flex: none; margin-left: auto; overflow: hidden; font-size: 12px; line-height: 16px; color: var(--ui-fmc-muted); font-variant-numeric: tabular-nums; white-space: nowrap; }

.ui-fmc__panel {
  display: grid;
  grid-template-rows: 0fr;
  transition: grid-template-rows 320ms var(--ui-fmc-ease);
}
.ui-fmc__group[data-open] .ui-fmc__panel { grid-template-rows: 1fr; }
.ui-fmc__panel-inner {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  min-height: 0;
  overflow: hidden;
  padding: 0;
  opacity: 0;
  transition: opacity 220ms ease, padding 320ms var(--ui-fmc-ease);
}
.ui-fmc__group[data-open] .ui-fmc__panel-inner { opacity: 1; padding: 0 0 4px; }
/* A long list scrolls inside the open group, so the card keeps a sane height */
.ui-fmc__group[data-open] .ui-fmc__panel-inner { max-height: 320px; overflow-x: hidden; overflow-y: auto; overscroll-behavior: contain; }

/* Options sit under the group's label, the checkbox lined up with its text */
.ui-fmc__option {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  height: 32px;
  padding: 0 8px 0 32px !important;
  border-radius: calc(var(--aui-radius-sm, 5px) + 1px);
  color: var(--ui-fmc-ink);
  transition: background-color 140ms ease;
}
.ui-fmc__option:hover { background: var(--ui-fmc-wash); transition-duration: 90ms; }
.ui-fmc__option-label { min-width: 0; text-align: start; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
/* Checkbox: 14px with a hairline, blue when picked; the check draws itself in */
.ui-fmc__box {
  display: grid;
  place-items: center;
  flex: none;
  width: 14px;
  height: 14px;
  border-radius: 4px;
  background: var(--ui-fmc-card);
  box-shadow: inset 0 0 0 0.5px var(--ui-fmc-box-ring), 0 1px 1px 0 rgba(0, 0, 0, 0.04);
  transition: background-color 160ms ease, box-shadow 160ms ease;
}
.ui-fmc__box svg {
  width: 12px;
  height: 12px;
  fill: none;
  stroke: var(--ui-fmc-check);
  stroke-width: 1.6;
  stroke-linecap: round;
  stroke-linejoin: round;
  stroke-dasharray: 12;
  stroke-dashoffset: 12;
  transition: stroke-dashoffset 240ms var(--ui-fmc-ease);
}
.ui-fmc__option[aria-checked="true"] .ui-fmc__box { background: var(--ui-fmc-accent); box-shadow: none; }
.ui-fmc__option[aria-checked="true"] .ui-fmc__box svg { stroke-dashoffset: 0; transition-delay: 40ms; }

/* ---------- Keyboard hints: the last row of the card ---------- */

.ui-fmc__hints {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  height: 32px;
  padding: 0 12px;
  border-top: 0.5px solid var(--ui-fmc-line);
  font-size: 12px;
  line-height: 16px;
  color: var(--ui-fmc-muted);
}
.ui-fmc__hint { display: inline-flex; align-items: center; gap: 2px; white-space: nowrap; }
.ui-fmc__hint > span { margin-left: 4px; }
.ui-fmc kbd {
  display: inline-grid;
  place-items: center;
  min-width: 16px;
  height: 16px;
  padding: 0 4px;
  border-radius: calc(var(--aui-radius-sm, 5px) - 1px);
  background: var(--ui-fmc-card);
  box-shadow: var(--ui-fmc-shadow);
  font-family: inherit;
  font-size: 10px;
  line-height: 16px;
  font-weight: 500;
  color: var(--ui-fmc-text);
}

@keyframes ui-fmc-chip-in { from { opacity: 0; transform: scale(0.9); } }
@keyframes ui-fmc-roll { from { opacity: 0; transform: translateY(60%); } to { opacity: 1; transform: none; } }

/* Narrow: a bit less side padding, shorter chips */
@container (max-width: 320px) {
  .ui-fmc__head { padding-left: 14px; }
  .ui-fmc__chips { padding-left: 14px; padding-right: 14px; }
  .ui-fmc__chip-label { max-width: 132px; }
}
/* Touch screens: taller rows and buttons */
@media (hover: none) and (pointer: coarse) {
  .ui-fmc__clear { height: 36px; }
  .ui-fmc__chip { height: 32px; }
  .ui-fmc__chip-x { width: 26px; height: 26px; }
  .ui-fmc__group-head { height: 44px; }
  .ui-fmc__option { height: 44px; }
  .ui-fmc__box { width: 18px; height: 18px; border-radius: 5px; }
  .ui-fmc__box svg { width: 14px; height: 14px; }
  .ui-fmc__hints { display: none; }
}
@media (prefers-reduced-motion: reduce) {
  .ui-fmc *, .ui-fmc *::before, .ui-fmc *::after { animation: none !important; transition: none !important; }
}

/* Dark mode: follows a .dark class or data-theme="dark" on any ancestor, e.g. <html> */
:where(.dark, [data-theme="dark"]) .ui-fmc {
  --ui-fmc-card: #1c1c1e;
  --ui-fmc-ink: var(--aui-ink, rgba(255, 255, 255, 0.9));
  --ui-fmc-strong: var(--aui-ink, #ffffff);
  --ui-fmc-text: var(--aui-muted, rgba(255, 255, 255, 0.62));
  --ui-fmc-muted: var(--aui-muted, rgba(255, 255, 255, 0.46));
  --ui-fmc-faint: var(--aui-placeholder, rgba(255, 255, 255, 0.3));
  --ui-fmc-icon: var(--aui-muted, rgba(255, 255, 255, 0.5));
  --ui-fmc-line: var(--aui-border, rgba(255, 255, 255, 0.08));
  --ui-fmc-fill: rgba(255, 255, 255, 0.08);
  --ui-fmc-fill-strong: rgba(255, 255, 255, 0.13);
  --ui-fmc-wash: var(--aui-subtle, rgba(255, 255, 255, 0.04));
  --ui-fmc-box-ring: var(--aui-border-strong, rgba(255, 255, 255, 0.28));
  --ui-fmc-accent: var(--aui-blue, #4fb0fe);
  --ui-fmc-check: #ffffff;
  --ui-fmc-focus: var(--aui-focus, rgba(77, 141, 255, 0.8));
  --ui-fmc-shadow: 0 0 0 0.5px rgba(255, 255, 255, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.4);
}
`,ln={up:[0,-1],down:[0,1],left:[-1,0],right:[1,0],diagonal:[-1,1]};function un({children:e,size:t=48,color:n,speed:r=3,direction:i=`diagonal`,reveal:a=!0,fade:o=70,className:s}){let c=(0,z.useRef)(null),[l,u]=(0,z.useState)(!a);(0,z.useEffect)(()=>{if(!a)return u(!0);let e=c.current;if(!e||typeof IntersectionObserver>`u`||window.matchMedia(`(prefers-reduced-motion: reduce)`).matches){u(!0);return}let t=new IntersectionObserver(e=>{e.some(e=>e.isIntersecting)&&(u(!0),t.disconnect())},{threshold:.2});return t.observe(e),()=>t.disconnect()},[a]);let[d,f]=ln[i]??ln.diagonal,p={"--ui-gb-size":`${t}px`,"--ui-gb-dx":`${d*t}px`,"--ui-gb-dy":`${f*t}px`,"--ui-gb-speed":`${Math.max(r,0)}s`,"--ui-gb-fade":`${o}%`,...n?{"--ui-gb-line":n}:{}};return(0,Q.jsxs)(`div`,{ref:c,className:[`ui-gb`,s].filter(Boolean).join(` `),style:p,"data-reveal":a?``:void 0,"data-shown":l?``:void 0,"data-static":r>0?void 0:``,children:[(0,Q.jsx)(`style`,{href:`ui-grid-background`,precedence:`default`,children:dn}),(0,Q.jsx)(`div`,{className:`ui-gb-grid`,"aria-hidden":`true`,children:(0,Q.jsx)(`div`,{className:`ui-gb-reveal`,children:(0,Q.jsx)(`div`,{className:`ui-gb-lines`})})}),(0,Q.jsx)(`div`,{className:`ui-gb-content`,children:e})]})}var dn=`
@property --ui-gb-r {
  syntax: "<percentage>";
  inherits: false;
  initial-value: 0%;
}

.ui-gb {
  --ui-gb-color: rgba(0, 0, 0, 0.07);
  --ui-gb-ease: cubic-bezier(0.22, 1, 0.36, 1);
  position: relative;
  isolation: isolate;
  overflow: hidden;
}

/* Edge fade: a still radial mask, so the drifting lines dissolve towards the sides */
.ui-gb-grid {
  position: absolute;
  inset: 0;
  z-index: 0;
  pointer-events: none;
  -webkit-mask-image: radial-gradient(ellipse at center, #000 20%, transparent var(--ui-gb-fade));
  mask-image: radial-gradient(ellipse at center, #000 20%, transparent var(--ui-gb-fade));
}

/* Reveal: a circle from the center grows until it reaches the corners */
.ui-gb-reveal {
  position: absolute;
  inset: 0;
  overflow: hidden;
}
.ui-gb[data-reveal] .ui-gb-reveal {
  --ui-gb-r: 0%;
  -webkit-mask-image: radial-gradient(circle farthest-corner at center, #000 var(--ui-gb-r), transparent calc(var(--ui-gb-r) + 12%));
  mask-image: radial-gradient(circle farthest-corner at center, #000 var(--ui-gb-r), transparent calc(var(--ui-gb-r) + 12%));
}
.ui-gb[data-reveal][data-shown] .ui-gb-reveal {
  animation: ui-gb-reveal 1.6s var(--ui-gb-ease) forwards;
}

/* The lines: one cell larger on every side, so a shift by one cell loops seamlessly */
.ui-gb-lines {
  position: absolute;
  inset: calc(var(--ui-gb-size) * -1);
  background-image:
    linear-gradient(to right, var(--ui-gb-line, var(--ui-gb-color)) 1px, transparent 1px),
    linear-gradient(to bottom, var(--ui-gb-line, var(--ui-gb-color)) 1px, transparent 1px);
  background-size: var(--ui-gb-size) var(--ui-gb-size);
  animation: ui-gb-drift var(--ui-gb-speed) linear infinite;
}
.ui-gb[data-static] .ui-gb-lines {
  animation: none;
}

.ui-gb-content {
  position: relative;
  z-index: 1;
  height: 100%;
}

@keyframes ui-gb-drift {
  from { transform: translate3d(0, 0, 0); }
  to { transform: translate3d(var(--ui-gb-dx), var(--ui-gb-dy), 0); }
}
@keyframes ui-gb-reveal {
  from { --ui-gb-r: 0%; }
  to { --ui-gb-r: 100%; }
}

@media (prefers-reduced-motion: reduce) {
  .ui-gb-lines { animation: none; }
  .ui-gb[data-reveal] .ui-gb-reveal { -webkit-mask-image: none; mask-image: none; animation: none; }
}

/* Dark mode: follows a .dark class or data-theme="dark" on any ancestor, e.g. <html> */
:where(.dark, [data-theme="dark"]) .ui-gb {
  --ui-gb-color: rgba(255, 255, 255, 0.07);
}
`;function fn({params:t,projects:i}){let o=t.get(`project`),s=t.get(`memory`),l=t.get(`view`)===`list`?`list`:`map`,d=ge(),[m,h]=(0,z.useState)(0),y=_(e=>a.graph(o,e),`graph:${o}:${d}:${m}`),b=_(e=>a.memories({project:o,limit:500},e),`cards:${o}:${d}:${m}`),x=ve(),C=x.aeo,w=_(e=>C?a.sessions(o,e):Promise.resolve(null),`answers:${C}:${o}:${d}`),T=_(e=>C?a.campaigns(e).catch(()=>null):Promise.resolve(null),`campaign-subjects:${C}:${d}`),E=(0,z.useMemo)(()=>{let e=new Map;for(let t of T.data?.campaigns??[])for(let n of t.messages)e.set(n.id,n.subject);return e},[T.data]),ee=r(),[j,N]=(0,z.useState)(`all`),[P,ie]=(0,z.useState)([]),[F,ae]=(0,z.useState)([]),[I,ce]=(0,z.useState)(t.get(`sessions`)===`1`),[le,fe]=(0,z.useState)(null),[he,_e]=(0,z.useState)(null),[be,xe]=(0,z.useState)(``),[De,Oe]=(0,z.useState)(!1),ke=(0,z.useRef)(new Map),Ae=(0,z.useRef)(null),je=(0,z.useRef)(null),B=(0,z.useMemo)(()=>{let e={};for(let t of i)e[t.id]=t.name;for(let t of y.data?.nodes??[])t.type===`project`&&!e[t.id]&&(e[t.id]=t.label);return e},[i,y.data]),V=(0,z.useMemo)(()=>new Map((b.data?.items??[]).map(e=>[e.memory_id,e])),[b.data]),Ne=(0,z.useMemo)(()=>new Map((w.data?.items??[]).map(e=>[e.session_id,e])),[w.data]),Pe=(0,z.useCallback)(e=>{let t=V.get(e);return t?{truth:v(t),verdict:t.verdict??null,engine:t.action?null:t.speaker??(t.app&&!v(t)?n(t.app):null),messageId:t.message_id??null,action:t.action??null,label:t.message_id?E.get(t.message_id)??null:null}:null},[V,E]),Fe=(0,z.useMemo)(()=>{let e=new Set;if(C)for(let t of b.data?.items??[])c(t)&&e.add(t.speaker??n(t.app));return[...e].sort()},[C,b.data]),H=(0,z.useMemo)(()=>({kinds:P.length?new Set(P):null,showReplaced:F.length===0||F.includes(`superseded`),showSessions:I,engines:C&&j!==`all`?new Set([j]):null}),[P,F,I,C,j]),Ie=F.length===0||F.includes(`active`),U=(0,z.useMemo)(()=>!y.data||C&&(!b.data&&!b.error||T.loading)?null:Me(Ie?y.data:{...y.data,nodes:y.data.nodes.filter(e=>e.type!==`memory`||e.status!==`active`)},H,ke.current,B,{aeo:C,personalLabel:x.personalHub,facts:C?e=>Pe(e):void 0}),[y.data,H,Ie,B,C,b.data,b.error,T.loading,Pe,x.personalHub]),W=U?U.nodes.filter(e=>e.type===`memory`).length:0,Le=(0,z.useMemo)(()=>{let e={};for(let t of y.data?.nodes??[]){if(t.type!==`memory`||!H.showReplaced&&t.status===`superseded`)continue;let n=t.kind??`other`;if(C){let e=Pe(t.id);if(e&&!e.truth&&!e.action&&H.engines&&!H.engines.has(e.engine??``))continue;n=e?.action?`action`:e?.truth?`truth`:e?.verdict??`none`}e[n]=(e[n]??0)+1}return e},[y.data,H.showReplaced,H.engines,C,Pe]),Re=C?[{key:`truth`,label:`Truth`,hint:`The brand's own fact, set in a campaign`,shape:(0,Q.jsx)(te,{})},...[`current`,`outdated`,`wrong`].map(e=>({key:e,label:ye[e],hint:g[e],shape:(0,Q.jsx)(S,{verdict:e})})),{key:`none`,label:`No verdict`,hint:g.none,shape:(0,Q.jsx)(S,{verdict:null})},{key:`action`,label:`Action`,hint:`A change made for AI engines, filled by its best result`,shape:(0,Q.jsx)(hn,{})}]:re.map(e=>({key:e,label:p[e],hint:f[e],shape:(0,Q.jsx)(gn,{kind:e})})),G=(0,z.useMemo)(()=>{let e=be.trim().toLowerCase();if(e.length<2||!U)return null;let t=new Set;for(let n of U.nodes)n.type===`memory`&&(V.get(n.id)?.statement??n.label).toLowerCase().includes(e)&&t.add(n.id);return t},[be,U,V]),ze=(0,z.useCallback)(e=>{L(`map`,{project:o,memory:e,view:l===`list`?`list`:null,sessions:I?`1`:null},!0)},[o,l,I]),Be=(0,z.useRef)(null);(0,z.useEffect)(()=>{if(!s||!U||l!==`map`||Be.current===s||!U.byId.has(s))return;Be.current=s;let e=window.setTimeout(()=>Ae.current?.centerOn(s,1.25),60);return()=>window.clearTimeout(e)},[s,U,l]),(0,z.useEffect)(()=>{s||(Be.current=null)},[s]);let Ve=e=>L(`map`,{project:e===`all`?null:e,view:l===`list`?`list`:null,sessions:I?`1`:null}),He=e=>L(`map`,{project:o,memory:s,view:e===`list`?`list`:null,sessions:I?`1`:null},!0),Ue=P.length+F.length,We=!!s,K=(0,z.useMemo)(()=>({top:118,right:We?440:64,bottom:92,left:24}),[We]),Ge=s?U?.replacedBy.get(s)??null:null,Ke=s?U?.replaces.get(s)??[]:[],qe=(0,z.useMemo)(()=>{if(!s||!U)return[];let e=new Set([s]),t=[],n=s;for(;;){let r=U.replaces.get(n)?.[0];if(!r||e.has(r))break;e.add(r),t.unshift(r),n=r}let r=[];for(n=s;;){let t=U.replacedBy.get(n);if(!t||e.has(t))break;e.add(t),r.push(t),n=t}return[...t,s,...r].map(e=>V.get(e)).filter(e=>!!e)},[s,U,V]),q=(0,z.useMemo)(()=>G?[...G].slice(0,6).map(e=>({id:e,card:V.get(e),node:U?.byId.get(e)})):[],[G,V,U]),Je=e=>ie(t=>t.length?t.includes(e)?t.filter(t=>t!==e):[...t,e]:[e]),Ye=(0,z.useCallback)(()=>{h(e=>e+1),D()},[]),J=C?W===1?`fact or claim`:`facts and claims`:W===1?`memory`:`memories`,Xe=`${e(W)} ${J}`,Y=U?U.hubs.filter(e=>!e.synthetic).length:0;return(0,Q.jsxs)(`div`,{className:`map-screen`,"data-panel":We||void 0,children:[(0,Q.jsxs)(`div`,{className:`map-top`,children:[(0,Q.jsxs)(`div`,{className:`map-top__row`,children:[(0,Q.jsxs)(`div`,{className:`map-title`,children:[(0,Q.jsx)(`h1`,{children:`Memory map`}),(0,Q.jsxs)(`p`,{children:[Xe,U?` · ${Y} ${Y===1?x.project:x.projects}`:``,U?.replacedBy.size?` · ${U.replacedBy.size} replaced, history kept`:``]})]}),(0,Q.jsx)(u,{"aria-label":`View`,size:`sm`,variant:`tray`,value:l,onChange:He,options:[{value:`map`,label:`Map`,icon:(0,Q.jsx)(ue,{})},{value:`list`,label:`List`,icon:(0,Q.jsx)(se,{})}]})]}),(0,Q.jsxs)(`div`,{className:`map-top__row map-top__row--tools`,children:[(0,Q.jsx)(Ee,{projects:i,value:o??`all`,onChange:Ve,allLabel:x.allProjects,ariaLabel:C?`Campaign`:`Project`}),C&&Fe.length>0&&(0,Q.jsx)(Te,{size:`sm`,"aria-label":`Engine`,className:`engine-select`,value:j,onChange:e=>N(e),options:[{value:`all`,label:`All engines`},...Fe.map(e=>({value:e,label:e}))]}),(0,Q.jsxs)(`div`,{className:`popover-wrap`,children:[(0,Q.jsxs)(R,{variant:`secondary`,size:`sm`,icon:(0,Q.jsx)(A,{}),"aria-expanded":De,"aria-controls":`map-filters`,onClick:()=>Oe(e=>!e),children:[`Filters`,Ue?` · ${Ue}`:``]}),De&&(0,Q.jsx)(_n,{onClose:()=>Oe(!1),id:`map-filters`,children:(0,Q.jsx)(on,{title:`Show on the map`,hints:!1,value:{kind:P,status:F},onChange:e=>{ie(e.kind??[]),ae(e.status??[])},defaultOpen:[`kind`,`status`],groups:[C?{id:`kind`,label:`Truth and verdicts`,options:Re.map(e=>({id:e.key,label:e.label}))}:{id:`kind`,label:`Kind`,options:re.map(e=>({id:e,label:p[e]}))},{id:`status`,label:`Status`,chipPrefix:`Status: `,options:[{id:`active`,label:`Current`},{id:`superseded`,label:`Replaced`}]}]})})]}),l===`map`&&(0,Q.jsx)(Ce,{size:`sm`,label:x.Sessions,checked:I,onChange:e=>ce(e.target.checked),className:`map-switch`}),(0,Q.jsxs)(`div`,{className:`map-search`,children:[(0,Q.jsx)(Se,{size:`sm`,type:`search`,"aria-label":C?`Find a fact or claim`:`Find a memory`,placeholder:C?`Find a fact or claim…`:`Find a memory…`,prefix:(0,Q.jsx)(M,{}),value:be,clearable:!0,onChange:e=>xe(e.target.value),onKeyDown:e=>{e.key===`Enter`&&q[0]&&(ze(q[0].id),xe(``))}}),G&&(0,Q.jsx)(`div`,{className:`search-pop`,role:`group`,"aria-label":`Matching memories`,children:q.length===0?(0,Q.jsxs)(`p`,{className:`search-pop__empty`,children:[`No memory matches “`,be,`”.`]}):(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(`p`,{className:`search-pop__count`,children:[G.size,` `,G.size===1?`match`:`matches`]}),q.map(e=>(0,Q.jsxs)(`button`,{type:`button`,className:`search-pop__row`,onClick:()=>{ze(e.id),xe(``)},children:[C?e.node?.truth?(0,Q.jsx)(te,{}):(0,Q.jsx)(S,{verdict:e.node?.verdict}):(0,Q.jsx)(k,{kind:e.node?.kind}),(0,Q.jsx)(`span`,{children:e.card?.statement??e.node?.label})]},e.id))]})})]})]})]}),l===`map`?(0,Q.jsxs)(`div`,{className:`map-canvas`,ref:je,children:[(0,Q.jsx)(un,{className:`map-grid`,size:44,speed:0,fade:78,children:(0,Q.jsx)(`div`,{className:`map-fill`})}),y.error&&!y.data?(0,Q.jsx)(`div`,{className:`map-center`,children:(0,Q.jsx)(oe,{error:y.error,onRetry:y.reload})}):U?W===0&&!Ue?(0,Q.jsx)(`div`,{className:`map-center`,children:C?(0,Q.jsx)(me,{icon:(0,Q.jsx)(ue,{}),title:i.length?`Nothing on the map yet`:`No campaigns yet`,text:i.length?`Read new answers, and what engines say about your campaigns shows up here.`:`Create a campaign with the facts you want engines to state.`,action:i.length?(0,Q.jsx)(R,{variant:`secondary`,size:`sm`,icon:(0,Q.jsx)(ne,{}),onClick:()=>L(`sessions`),children:`Read new answers`}):(0,Q.jsx)(R,{variant:`secondary`,size:`sm`,onClick:()=>L(`campaigns`,{new:`1`}),children:`Create a campaign`})}):(0,Q.jsx)(me,{icon:(0,Q.jsx)(ue,{}),title:`No memories yet`,text:`Read your Claude Code and Codex sessions, and what your agents learn shows up here.`,action:(0,Q.jsx)(R,{variant:`secondary`,size:`sm`,icon:(0,Q.jsx)(ne,{}),onClick:()=>L(`sessions`),children:`Read sessions`})})}):(0,Q.jsx)(kt,{ref:Ae,model:U,positions:ke.current,selectedId:s,focusKind:le,searchIds:G,reducedMotion:ee,insets:K,onSelect:ze,onHubClick:e=>Ve(e),onHover:_e,ariaLabel:`Memory map: ${Xe} around ${U.hubs.length} hubs. Drag to move, scroll to zoom, plus and minus keys zoom, 0 fits. The List view has the same memories as a table.`}):(0,Q.jsx)(`div`,{className:`map-center`,children:(0,Q.jsx)(we,{phases:[`Loading memories`,`Laying out the map`],interval:900,size:`sm`})}),he&&U&&(0,Q.jsx)(pn,{info:he,cardById:V,model:U,projectNames:B,canvas:je.current,sessionById:Ne}),U&&W>0&&(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(mn,{items:Re,counts:Le,active:P,onToggle:Je,onFocus:fe,showSessions:I,sessionLabel:C?`Answer`:`Session`}),(0,Q.jsxs)(`div`,{className:`zoom`,role:`group`,"aria-label":`Zoom`,children:[(0,Q.jsx)(Bt,{content:`Zoom in`,shortcut:`+`,side:`left`,children:(0,Q.jsx)(`button`,{type:`button`,className:`icon-btn icon-btn--raised`,"aria-label":`Zoom in`,onClick:()=>Ae.current?.zoomBy(1.35),children:(0,Q.jsx)(pe,{})})}),(0,Q.jsx)(Bt,{content:`Zoom out`,shortcut:`−`,side:`left`,children:(0,Q.jsx)(`button`,{type:`button`,className:`icon-btn icon-btn--raised`,"aria-label":`Zoom out`,onClick:()=>Ae.current?.zoomBy(1/1.35),children:(0,Q.jsx)(O,{})})}),(0,Q.jsx)(Bt,{content:`Fit everything`,shortcut:`0`,side:`left`,children:(0,Q.jsx)(`button`,{type:`button`,className:`icon-btn icon-btn--raised`,"aria-label":`Fit everything`,onClick:()=>Ae.current?.fit(),children:(0,Q.jsx)(de,{})})})]})]})]}):(0,Q.jsx)(vn,{cards:b.data?.items??[],loading:!b.data,error:b.error,kinds:H.kinds,legendOf:e=>C?e.action?`action`:v(e)?`truth`:e.verdict??`none`:e.kind,engineOk:e=>!H.engines||!c(e)||H.engines.has(e.speaker??n(e.app)),showReplaced:H.showReplaced,showActive:Ie,query:be,projectNames:B,selectedId:s,onSelect:ze}),s&&(0,Q.jsx)(Kt,{id:s,projectNames:B,replacedBy:Ge,replaces:Ke,chain:qe,aeo:C?{cards:b.data?.items??[],sessionById:Ne}:null,onClose:()=>ze(null),onSelect:e=>ze(e),onChanged:Ye},s)]})}function pn({info:t,cardById:n,model:r,projectNames:a,canvas:o,sessionById:s}){let c=ve(),l=t.node,u=o?.clientWidth??1e3,d=o?.clientHeight??700,f=t.x+18+300>u?t.x-18-300:t.x+18,p=Math.max(12,Math.min(d-180,t.y-24)),m=null;if(l.type===`memory`&&l.actionId){let e=n.get(l.id)?.action;m=(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(`p`,{className:`map-tip__title`,children:e?.title??l.label}),(0,Q.jsxs)(`p`,{className:`map-tip__meta`,children:[`Action · `,e?.status??`—`,` · `,e?.live_at?`live since ${i(e.live_at)}`:`not live yet`]}),e&&e.outcomes.length>0&&(0,Q.jsx)(`div`,{className:`map-tip__chips map-tip__chips--wrap`,children:e.outcomes.map(e=>(0,Q.jsx)(w,{e},e.engine))}),(0,Q.jsx)(`p`,{className:`map-tip__hint`,children:`Click for its progress, or open it in Actions`})]})}else if(l.type===`memory`){let e=n.get(l.id),t=r.replacedBy.get(l.id),o=t?n.get(t):void 0,s=e?.project_ids.length?e.project_ids.map(e=>a[e]??e).join(` + `):l.projectId?a[l.projectId]??l.projectId:c.everywhere,u=c.aeo&&!l.truth&&l.messageId?[...n.values()].find(e=>e.message_id===l.messageId&&v(e)&&e.status===`active`):void 0;m=(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(`div`,{className:`map-tip__chips`,children:[c.aeo?l.truth?(0,Q.jsx)(I,{}):(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(N,{verdict:l.verdict}),l.engine&&(0,Q.jsx)(F,{app:`engine`,label:l.engine})]}):(0,Q.jsx)(fe,{kind:l.kind??`other`}),l.status&&l.status!==`active`&&(0,Q.jsx)(ce,{status:l.status})]}),(0,Q.jsx)(`p`,{className:`map-tip__text${l.status===`superseded`?` is-struck`:``}`,children:e?.statement??l.label}),o&&(0,Q.jsxs)(`p`,{className:`map-tip__next`,children:[(0,Q.jsx)(`span`,{children:`Now:`}),` `,o.statement]}),u&&(0,Q.jsxs)(`p`,{className:`map-tip__next`,children:[(0,Q.jsx)(`span`,{children:`Truth:`}),` `,u.statement]}),(0,Q.jsxs)(`p`,{className:`map-tip__meta`,children:[s+(l.at?` · ${i(l.at)}`:``),e?` · ${e.citations} ${e.citations===1?`quote`:`quotes`}`:``]}),(0,Q.jsx)(`p`,{className:`map-tip__hint`,children:c.aeo&&!l.truth?`Click for the answer it came from and its history`:`Click to see its history and evidence`})]})}else if(l.type===`project`)m=(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(`p`,{className:`map-tip__title`,children:l.synthetic?c.personalHub:l.label}),(0,Q.jsxs)(`p`,{className:`map-tip__meta`,children:[e(l.count),` `,c.aeo?l.count===1?`fact or claim`:`facts and claims`:l.count===1?`memory`:`memories`,l.synthetic?` ${c.personalHint}`:``]}),!l.synthetic&&(0,Q.jsxs)(`p`,{className:`map-tip__hint`,children:[`Click to show only this `,c.project]})]});else{let e=s.get(l.id);m=(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(`div`,{className:`map-tip__chips`,children:[(0,Q.jsx)(F,{app:l.app,label:e?.engine_label}),(0,Q.jsxs)(`span`,{className:`map-tip__meta`,children:[c.aeo?`Answer`:`Session`,` · `,i(l.at)]})]}),(0,Q.jsx)(`p`,{className:`map-tip__text`,children:l.label})]})}return(0,Q.jsx)(`div`,{className:`map-tip`,style:{left:f,top:p},role:`tooltip`,"data-id":l.id===`__personal__`?void 0:l.id,children:m})}function mn({items:e,counts:t,active:n,onToggle:r,onFocus:i,showSessions:a,sessionLabel:o}){return(0,Q.jsxs)(`div`,{className:`legend`,role:`group`,"aria-label":`Legend. Hover a group to highlight it, click to show only that group.`,children:[(0,Q.jsx)(`ul`,{className:`legend__kinds`,children:e.filter(e=>(t[e.key]??0)>0).map(e=>{let a=n.length===0||n.includes(e.key);return(0,Q.jsx)(`li`,{children:(0,Q.jsxs)(`button`,{type:`button`,className:`legend__kind`,"aria-pressed":n.includes(e.key),"data-off":!a||void 0,title:`${e.hint}. Click to show only these.`,onClick:()=>r(e.key),onPointerEnter:()=>i(e.key),onPointerLeave:()=>i(null),onFocus:()=>i(e.key),onBlur:()=>i(null),children:[(0,Q.jsx)(`span`,{className:`legend__shape`,children:e.shape}),(0,Q.jsx)(`span`,{className:`legend__name`,children:e.label}),(0,Q.jsx)(`span`,{className:`legend__num`,children:t[e.key]??0})]})},e.key)})}),(0,Q.jsxs)(`ul`,{className:`legend__keys`,children:[(0,Q.jsxs)(`li`,{children:[(0,Q.jsxs)(`svg`,{width:`26`,height:`10`,"aria-hidden":`true`,children:[(0,Q.jsx)(`line`,{x1:`1`,y1:`5`,x2:`19`,y2:`5`,className:`legend-replaced`}),(0,Q.jsx)(`path`,{d:`M18 1.8 25 5 18 8.2Z`,className:`legend-arrow`})]}),`Replaced by`]}),(0,Q.jsxs)(`li`,{children:[(0,Q.jsx)(`svg`,{width:`14`,height:`12`,"aria-hidden":`true`,children:(0,Q.jsx)(`circle`,{cx:`7`,cy:`6`,r:`4.5`,className:`legend-faded`})}),`Old version`]}),a&&(0,Q.jsxs)(`li`,{children:[(0,Q.jsx)(`svg`,{width:`12`,height:`12`,"aria-hidden":`true`,children:(0,Q.jsx)(`rect`,{x:`2`,y:`2`,width:`8`,height:`8`,rx:`1.6`,className:`legend-session`})}),o]})]})]})}function hn(){return(0,Q.jsx)(`svg`,{width:`16`,height:`12`,viewBox:`0 0 16 12`,"aria-hidden":`true`,children:(0,Q.jsx)(`rect`,{x:`1`,y:`1.5`,width:`14`,height:`9`,rx:`2`,className:`legend-action`})})}function gn({kind:e}){let t=b(e);return(0,Q.jsx)(`svg`,{width:`12`,height:`12`,viewBox:`-6 -6 12 12`,"aria-hidden":`true`,children:e===`constraint`?(0,Q.jsx)(`rect`,{x:-3.6,y:-3.6,width:7.2,height:7.2,rx:1,transform:`rotate(45)`,style:{fill:t}}):e===`decision`?(0,Q.jsx)(`rect`,{x:-4.3,y:-4.3,width:8.6,height:8.6,rx:2.2,style:{fill:t}}):(0,Q.jsx)(`circle`,{r:4.6,style:{fill:t}})})}function _n({children:e,onClose:t,id:n}){let r=(0,z.useRef)(null);return(0,z.useEffect)(()=>{let e=e=>{let n=r.current?.parentElement;n&&!n.contains(e.target)&&t()};return document.addEventListener(`pointerdown`,e),()=>{document.removeEventListener(`pointerdown`,e)}},[t]),(0,Q.jsx)(`div`,{className:`popover`,ref:r,id:n,onKeyDown:e=>{e.key===`Escape`&&(e.stopPropagation(),t())},children:e})}function vn({cards:e,loading:t,error:n,kinds:r,legendOf:a,engineOk:o,showReplaced:s,showActive:l,query:u,projectNames:d,selectedId:f,onSelect:p}){let m=ve(),h=u.trim().toLowerCase(),g=e.filter(e=>(!r||r.has(a(e)))&&o(e)&&(s||e.status!==`superseded`)&&(l||e.status!==`active`)&&(!h||e.statement.toLowerCase().includes(h)));return n&&!e.length?(0,Q.jsx)(`div`,{className:`list-wrap`,children:(0,Q.jsx)(oe,{error:n})}):t?(0,Q.jsx)(`div`,{className:`list-wrap`,children:(0,Q.jsx)(we,{phases:[m.aeo?`Loading facts and claims`:`Loading memories`],size:`sm`})}):(0,Q.jsxs)(`div`,{className:`list-wrap`,children:[(0,Q.jsxs)(`table`,{className:`mem-table`,children:[(0,Q.jsx)(`caption`,{className:`sr-only`,children:m.aeo?`Facts and claims, newest first`:`Memories, newest first`}),(0,Q.jsx)(`thead`,{children:(0,Q.jsxs)(`tr`,{children:[(0,Q.jsx)(`th`,{scope:`col`,children:m.aeo?`Verdict`:`Kind`}),(0,Q.jsx)(`th`,{scope:`col`,children:m.aeo?`Fact or claim`:`Memory`}),m.aeo&&(0,Q.jsx)(`th`,{scope:`col`,children:`Engine`}),(0,Q.jsx)(`th`,{scope:`col`,children:m.aeo?`Campaign`:`Applies to`}),(0,Q.jsx)(`th`,{scope:`col`,children:`Status`}),(0,Q.jsx)(`th`,{scope:`col`,children:`Since`})]})}),(0,Q.jsx)(`tbody`,{children:g.map(e=>(0,Q.jsxs)(`tr`,{"data-selected":e.memory_id===f||void 0,onClick:()=>p(e.memory_id),children:[(0,Q.jsx)(`td`,{children:m.aeo?e.action?(0,Q.jsx)(le,{tone:`info`,children:`Action`}):v(e)?(0,Q.jsx)(I,{}):(0,Q.jsx)(N,{verdict:e.verdict}):(0,Q.jsx)(fe,{kind:e.kind})}),(0,Q.jsx)(`td`,{className:`mem-table__statement`,children:(0,Q.jsx)(`button`,{type:`button`,className:`link-btn link-btn--plain${e.status===`superseded`?` is-struck`:``}`,onClick:t=>{t.stopPropagation(),p(e.memory_id)},children:e.statement})}),m.aeo&&(0,Q.jsx)(`td`,{children:c(e)?(0,Q.jsx)(F,{app:e.app,label:e.speaker}):(0,Q.jsx)(`span`,{className:`muted`,children:e.action?`Host app`:`—`})}),(0,Q.jsx)(`td`,{children:(0,Q.jsx)(`span`,{className:`tags`,children:e.project_ids.length===0?(0,Q.jsx)(j,{id:null,none:m.everywhere}):e.project_ids.map(e=>(0,Q.jsx)(j,{id:e,name:d[e]},e))})}),(0,Q.jsx)(`td`,{children:(0,Q.jsx)(ce,{status:e.status})}),(0,Q.jsx)(`td`,{className:`mem-table__date`,children:i(e.valid_from)})]},e.memory_id))})]}),g.length===0&&(0,Q.jsx)(`p`,{className:`muted list-empty`,children:`Nothing matches these filters.`})]})}export{fn as MapScreen};