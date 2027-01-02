import {env} from 'cloudflare:workers';
import {AfterMount} from './after-mount';
import {getChatGPTUser,chatGPTSignInPath} from './chatgpt-auth';
export const dynamic='force-dynamic';
const project="https://mickeywzt.github.io/real-time-midi-call-response/";
function Mark(){
  return <a className="brand" href="/"><img width="35" height="35" src="/favicon.svg" alt=""/>Music Dialogue</a>;
}
// A silent schematic of the piano roll. Playback always starts in the studio.
function Roll(){
 return <a href="/studio" className="roll" aria-label="Open the piano studio">
   <div className="track"><span><i/>You</span><span><i/>AI reply</span></div>
   <div className="grid" aria-hidden="true">
   {Array.from({length:4},(_,k)=><div key={k} className="measure"><small>0{k+1}</small></div>)}
   {[[2,60,8],[2,75,8],[2,90,8],[3,33,3],[7,22,5],[13,30,2],[16,44,7],[17,67,7],[17,82,7],[24,33,3],[28,22,4],[33,12,10],[33,50,8],[33,65,8],[33,80,8],[44,22,3],[47,34,4],[53,29,4],[53,58,8],[53,73,8],[53,88,8],[58,19,2],[61,14,6],[68,22,4],[70,53,7],[70,68,7],[70,83,7],[73,30,4],[78,40,5],[84,26,12],[84,41,12],[84,56,12],[84,71,12]].map(([x,y,w],i)=><i key={i} style={{left:x+'%',top:y+'%',width:w+'%',background:x<52?'var(--blue)':'var(--coral)'}}/>)}
   <div className="needle"/></div>
   <div className="keys" aria-hidden="true">{Array.from({length:28},(_,i)=><span key={i} className={i===9||i===11||i===14?'lit':''}>{![2,6].includes(i%7)&&<b/>}</span>)}</div>
 </a>
}
export default async function Page(){
 const sites=env.MD_AUTH==='sites';
 const user=sites?await getChatGPTUser():null;
 return <div className="shell" data-md-analytics={env.MD_AUTH==='global'?'':undefined}>
  <link rel="stylesheet" href="/model-setup.css"/>
  <link rel="stylesheet" href="/metrics.css"/>
  <AfterMount src="/assets/home-setup.js"/>
  <header><Mark/><nav><a href="/studio?open=library">My library</a><a className="account" href={!sites||user?'/studio?open=account':chatGPTSignInPath('/studio?open=account')} target="_top">{user||!sites?'Account':'Sign in'}</a></nav></header>
  <main>
   <div className="intro"><div><p className="kicker">Piano studio &nbsp; / &nbsp; {sites?'1.0':'1.1'}</p>
    <h1>Your phrase<span>.</span><br/>An AI reply<em>.</em></h1>
    <p className="copy">Play a few notes. Let go and hear the piano answer. Save both parts to your private library or take the MIDI into your next session.</p>
    <div className="actions"><a className="primary" href="/studio">Open studio</a><a href="#setup">How to play</a></div>
    </div><Roll/></div>
   <div id="setup" className="setup">
    <div><h2>Play as a guest</h2><p>Use the on-screen keys, your computer keyboard or a MIDI controller. Your first note starts a take.</p></div>
    <div><h2>Hear an AI reply</h2><p>AI replies require AMT Small. Download it once (512 MB) or open your local file. Play at least two notes, then release the keys.</p></div>
    <div><h2>Keep both parts</h2><p>Choose Save to finish the take. Download a MIDI file as a guest or sign in{sites?' with ChatGPT':''} to save privately and replay on another device.</p></div>
   </div>
  </main>
  <footer><a href={project}>Music Dialogue project</a><a href={project+'#guitar'}>Guitar</a><a href="/privacy">Privacy &amp; credits</a>{env.MD_AUTH==='global'&&<a href="/privacy#analytics">Analytics choices</a>}</footer>
 </div>
}
