const assert=require('node:assert/strict');
require(process.argv[2])().then(m=>{
 let n=0;const eq=(a,b)=>{assert.deepEqual(a,b);n++};const rejects=f=>{assert.throws(f);n++};
 eq(m.chatAvailable(),true);eq(m.chatAiDisclosure(),'You are talking to an AI.');eq(m.chatMemoryEstimate('x',{}),123);
 rejects(()=>new m.ChatSession('fail',{}));rejects(()=>new m.ChatSession('x',{embeddings:true}));eq(m.chatLiveSessions(),0);
 const s=new m.ChatSession('x',{chatTemplate:'gemma',useMmap:false,gpuLayers:0,contextSize:2048});eq(s.contextSize(),2048);eq(s.templateName(),'probe-template');
 const msgs=[{role:'system',content:'hello'},{role:'user',content:'日本語'}];
 eq(s.countTokens(msgs),9);const opts={maxTokens:7,seed:0xffffffff,stop:['STOP']};
 let r=s.generate(msgs,opts,null);eq(r.status,0);eq(r.text,'Grüße');eq(r.failed,false);eq(m.chatLiveStrings(),0);
 r=s.generate(msgs,{prefillOnly:true},null);eq(r.text,'');eq(r.status,0);eq(m.chatLiveStrings(),0);
 let chunks=[];r=s.generate(msgs,opts,p=>chunks.push(p));eq(r.status,0);eq(r.failed,false);eq(chunks.length,2);eq(Array.from(chunks[0]),[0xe6,0x97]);
 eq(new TextDecoder().decode(new Uint8Array([...chunks[0],...chunks[1]])),'日');
 const error=new Error('token');r=s.generate(msgs,opts,()=>{throw error});eq(r.failed,true);eq(r.error,error);eq(r.status,40);
 const many=['日本語','too long','b'].map(content=>({role:'user',content}));
 r=s.generateMany(many,2,opts);eq(r.status,0);eq(r.texts,['0:日本語',null,'2:b']);eq(r.failed,false);eq(m.chatLiveStrings(),0);
 r=s.generateMany(many,65,{});eq(r.status,1);eq(r.texts,[]);eq(s.generateMany([],2,{}).texts,[]);
 r=s.completeMany(['<|plamo:tag|>日本語','too long','b'],2,opts);eq(r.status,0);eq(r.texts,['0:<|plamo:tag|>日本語',null,'2:b']);eq(m.chatLiveStrings(),0);
 r=s.completeMany([''],2,{});eq(r.status,21);eq(r.texts,[]);eq(s.completeMany([],2,{}).texts,[]);
 const raw='<|plamo:op|>input lang=English\n日本語';
 r=s.complete(raw,opts,null);eq(r.status,0);eq(r.text,'Raw 日');eq(r.failed,false);
 chunks=[];r=s.complete(raw,opts,p=>chunks.push(p));eq(r.status,0);eq(chunks.length,2);eq(new TextDecoder().decode(new Uint8Array([...chunks[0],...chunks[1]])),'Raw 日');
 r=s.complete('',{},null);eq(r.status,21);eq(r.message,'empty prompt');rejects(()=>s.complete('a\0b',{},null));
 const rawError=new Error('raw');r=s.complete(raw,opts,()=>{throw rawError});eq(r.failed,true);eq(r.error,rawError);eq(r.status,40);
 s.setAbortCallback(()=>false);r=s.generate(msgs,opts,null);eq(r.status,40);eq(r.failed,false);eq(m.chatLiveStrings(),0);
 const abortError=new Error('abort');s.setAbortCallback(()=>{throw abortError});r=s.generate(msgs,opts,null);eq(r.failed,true);eq(r.error,abortError);eq(r.status,40);
 s.setAbortCallback(null);r=s.generate(msgs,opts,()=>s.close());eq(r.failed,true);eq(r.error.message.includes('re-entry'),true);eq(m.chatLiveSessions(),1);
 s.reset();eq(m.chatResets(),1);s.close();s.close();rejects(()=>s.contextSize());s.delete();eq(m.chatLiveSessions(),0);
 const selfDeleting=new m.ChatSession('x',{});r=selfDeleting.generate(msgs,opts,()=>selfDeleting.delete());eq(r.failed,true);eq(m.chatLiveSessions(),0);
 // First callback may delete its Embind owner; the local shared state owns the
 // native context through the rest of the call. A second .delete() is caught.
 eq(m.chatLiveStrings(),0);console.log('PASS WASM chat: '+n+' assertions');
}).catch(e=>{console.error(e);process.exitCode=1});
