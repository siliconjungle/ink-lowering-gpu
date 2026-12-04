import assert from 'node:assert/strict';
import {createDevice,graphCapacity,dispatchCount} from '../devices/compute.mjs';
globalThis.GPUBufferUsage={MAP_READ:1,COPY_SRC:4,COPY_DST:8,STORAGE:128};globalThis.GPUShaderStage={COMPUTE:4};globalThis.GPUMapMode={READ:1};
let live=0,peak=0,allocations=0,dispatches=0;
// Each dispatch records the pipeline and bindings current at that point, as
// WebGPU does; one pass may carry many dispatches.
// Mapped bytes are poisoned on readback unmap. Only the first owning copy may
// escape; stripping a header must not copy the already-owned readback again.
const mappedReadback=new WeakSet(),ownedReadback=new WeakSet();let headerCopies=0;
const originalSlice=Uint32Array.prototype.slice;
Uint32Array.prototype.slice=function(...args){if(ownedReadback.has(this.buffer))headerCopies++;const result=originalSlice.apply(this,args);if(mappedReadback.has(this.buffer))ownedReadback.add(result.buffer);return result;};
const device={limits:{maxStorageBuffersPerShaderStage:8,maxComputeWorkgroupsPerDimension:65535,maxBufferSize:1<<25,maxStorageBufferBindingSize:1<<25},lost:new Promise(()=>{}),pushErrorScope(){},async popErrorScope(){return null},
 createBuffer({size,usage}){live+=size;peak=Math.max(peak,live);allocations++;const data=new ArrayBuffer(size);if(usage&GPUBufferUsage.MAP_READ)mappedReadback.add(data);let dead=false;return {size,data,getMappedRange(){return data},unmap(){if(usage&GPUBufferUsage.MAP_READ)new Uint32Array(data).fill(0xdeadbeef)},async mapAsync(){},destroy(){if(!dead){live-=size;dead=true}}};},
 createBindGroupLayout(x){return x},createPipelineLayout(x){return x},createShaderModule(x){return x},async createComputePipelineAsync({compute}){return {kind:compute.module.code,getBindGroupLayout(){return {}}}},createBindGroup(x){return x},
 createCommandEncoder(){const commands=[];return {beginComputePass(){let pipe,group;return {setPipeline(p){pipe=p},setBindGroup(_,g){group=g},dispatchWorkgroups(){const pipe0=pipe,group0=group;commands.push(()=>{const pipe=pipe0,group=group0;dispatches++;const b=group.entries.map(e=>new Uint32Array(e.resource.buffer.data));const out=b.at(-1);if(pipe.kind==='filter'){let n=0;for(let i=0;i<b[0][0];i++)if(b[0][i+1]>b[1][0])out[++n]=b[0][i+1];out[0]=n;}else if(pipe.kind==='direct-map'){const dst=b[1];dst[0]=b[0][0];for(let i=0;i<b[0][0];i++)dst[i+1]=(b[0][i+1]+1)>>>0;}else if(pipe.kind==='map'){out[0]=b[0][0];for(let i=0;i<b[0][0];i++)out[i+1]=(b[0][i+1]+1)>>>0;}else if(pipe.kind==='sum'){let n=0;for(let i=0;i<b[0][0];i++)n=(n+b[0][i+1])>>>0;out[0]=n;}else throw Error('mock shader');})},end(){}}},copyBufferToBuffer(a,offset,b,target,bytes){commands.push(()=>new Uint8Array(b.data,target,bytes).set(new Uint8Array(a.data,offset,bytes)))},finish(){return commands}}},queue:{submit(lists){for(const list of lists)for(const f of list)f()}},destroy(){}};
Object.defineProperty(globalThis,'navigator',{value:{gpu:{async requestAdapter(){return {async requestDevice(){return device}}}}}});
globalThis.fetch=async url=>({async text(){return String(url).split('/').at(-1)}});
const list={kind:'list',element:{kind:'u32'}},word={kind:'u32'};
device.queue.writeBuffer = (buffer, offset, words) => {
  new Uint32Array(buffer.data, offset, words.length).set(words);
};
const graph=(op,result,args,kind,indices)=>({nodes:[{id:0,op,args:args.map(param=>({param})),result,capacity:{kind,args:indices},shader:op,ordered:op!=='map',workgroup_size:op==='map'?64:1}],output:{node:0}});
const functions=[{graph_required:true,graph:graph('filter',list,[0,1],'same',[0]),result:list},{shader:'direct-map',graph_required:false,graph:graph('map',list,[0],'same',[0]),result:list},{graph_required:true,graph:graph('sum',word,[0],'one',[]),result:word}];
const packedWidth=t=>t.kind==='list'?packedWidth(t.element):t.kind==='vector'?t.size*packedWidth(t.element):t.kind==='record'?t.fields.reduce((n,f)=>n+packedWidth(f.type),0):1;
const engineOptions={root:new URL('http://mock/'),enabled:true,onLost(){},fail(s){throw Error(s)},numericDestination(t,d){if(t.kind!=='list'||!(d instanceof Uint32Array)||t.element.kind!=='u32')throw Error('dtype');return new Uint32Array(d.buffer,d.byteOffset,d.byteLength/4);},width:packedWidth,unpack(w,t){return t.kind==='list'?[...w]:w[0]},MAX_BYTES:1024*1024};
const engine=createDevice(engineOptions);
function plan(input,iterations=1){return {inputs:new Map([['xs',{index:0}]]),feedback:new Map(),constants:[{words:Uint32Array.from(input),type:list,count:input.length},{words:Uint32Array.of(2),type:word,count:1}],steps:[{f:functions[0],args:[{kind:'constant',index:0,count:input.length},{kind:'constant',index:1,count:1}],count:input.length},{f:functions[1],args:[{kind:'step',index:0,count:input.length}],count:input.length},{f:functions[2],args:[{kind:'step',index:1,count:input.length}],count:1}],outputs:['result'],ids:new Map([['result',2]]),iterations,reason:null};}
const p=plan([1,3,2,4],3);
assert.deepEqual(engine.preparation(p),{device:false,shaders:[['filter',false],['map',false],['sum',false]]});
await engine.prepare(p);
assert.deepEqual(engine.preparation(p),{device:true,shaders:[['filter',true],['map',true],['sum',true]]});
assert.deepEqual(engine.preparation({steps:[{f:{shader:'unprepared'}}]}),{device:true,shaders:[['unprepared',false]]});
const preparation=engine.preparation(p);preparation.shaders[0][1]=false;
assert.equal(engine.preparation(p).shaders[0][1],true);
const result=await engine.run(p);
assert.equal(result.values.result,9);assert.equal(result.counters.dispatches,9);assert.equal(dispatches,9);assert.equal(result.counters.upload_bytes,24);assert.equal(result.counters.readback_bytes,4);assert.equal(result.counters.live_buffer_bytes,peak);assert.equal(allocations,6);assert.equal(live,0);assert.deepEqual([...p.constants[0].words],[1,3,2,4]);
const empty=plan([]);await engine.prepare(empty);assert.equal((await engine.run(empty)).values.result,0);assert.equal(live,0);
const patched = plan([1, 3, 2, 4]);
patched.inputs.set('xs', {index: 0, type: list, count: 4});
const patchedResident = await engine.open(patched);
const liveBefore = live;
assert.equal((await engine.writeRanges(patchedResident, patched, 'xs', [
  {wordOffset: 0, words: Uint32Array.of(6)},
  {wordOffset: 3, words: Uint32Array.of(12)},
])).counters.upload_bytes, 8);
assert.equal(live, liveBefore);
await engine.advance(patchedResident, patched, 1);
assert.deepEqual((await engine.read(patchedResident, patched, {outputs: ['result']})).values, {result: 24});
engine.closeSession(patchedResident);
assert.equal(live, 0);
for(const input of [[1,3,2,4],[0,1],[]]) {
  const feedback=plan(input,3);feedback.feedback.set('xs',1);
  await engine.prepare(feedback);const actual=await engine.run(feedback);
  const final=input.filter(x=>x>2).map(x=>x+3);
  assert.equal(actual.values.result,final.reduce((a,b)=>a+b,0));
  assert.equal(actual.counters.upload_bytes,input.length*4+8);
  assert.equal(actual.counters.readback_bytes,4);
  assert.equal(actual.counters.dispatches,9);
  assert.equal(actual.counters.resident_copy_bytes,4*(input.length+1)*4);
  assert.equal(live,0);
}
// Empty graphs expose identity inputs, so feedback destinations alias outputs.
// An unused filter forces graph execution. Copying destinations immediately
// would corrupt swaps; copying after the final iteration would alter outputs.
for(const iterations of [1,2,3]) {
  const identity={graph_required:true,result:list,graph:{nodes:[],output:{param:0}}};
  const p={iterations,reason:null,inputs:new Map([['a',{index:0}],['b',{index:1}]]),
    constants:[{words:Uint32Array.of(1,2),type:list,count:2},{words:Uint32Array.of(7,9),type:list,count:2},{words:Uint32Array.of(2),type:word,count:1}],
    steps:[{f:identity,args:[{kind:'constant',index:0,count:2}],count:2},{f:identity,args:[{kind:'constant',index:1,count:2}],count:2},{f:functions[0],args:[{kind:'constant',index:0,count:2},{kind:'constant',index:2,count:1}],count:2}],
    feedback:new Map([['a',1],['b',0]]),outputs:['a','b'],ids:new Map([['a',0],['b',1]])};
  await engine.prepare(p);const result=await engine.run(p);
  assert.deepEqual(result.values,iterations%2?{a:[1,2],b:[7,9]}:{a:[7,9],b:[1,2]});
  assert.equal(result.counters.resident_copy_bytes,(iterations-1)*48);
  assert.equal(result.counters.upload_bytes,28);assert.equal(result.counters.readback_bytes,24);
  assert.equal(result.counters.dispatches,iterations);assert.equal(live,0);
}
const mismatch=plan([1]);mismatch.feedback.set('xs',2);await engine.prepare(mismatch);
await assert.rejects(engine.run(mismatch),/capacity\/type mismatch/);assert.equal(live,0);
const bounded=createDevice({root:new URL('http://mock/'),enabled:true,onLost(){},fail(s){throw Error(s)},width:()=>1,unpack:()=>0,MAX_BYTES:70});
const over=plan([1,2,3,4]);over.feedback.set('xs',1);await bounded.prepare(over);
await assert.rejects(bounded.run(over),/buffer limits/);assert.equal(live,0);bounded.close();
assert.deepEqual(graphCapacity({nodes:[{args:[{param:0},{param:1}],capacity:{kind:'min',args:[0,1]}}],output:{node:0}},[7,3]),{capacities:[3],outputCount:3});
assert.throws(()=>graphCapacity({nodes:[{args:[{param:0},{param:1}],capacity:{kind:'sum',args:[0,1]}}],output:{node:0}},[0xffffffff,1]),/capacity/);
// Captured graph sessions retain buffers/inputs, preserve dynamic extents,
// return owned results and allocate no new device buffers on repeated runs.
const residentPlan=plan([1,3,2,4]);const resident=await engine.capture(residentPlan),allocated=allocations;
assert.equal(resident.setup.upload_bytes,24);assert.ok(live>0);
residentPlan.constants[0].words.fill(99);
const first=await resident.run();assert.equal(first.values.result,9);assert.equal(first.counters.upload_bytes,0);assert.equal(first.counters.readback_bytes,4);assert.equal(first.counters.dispatches,3);assert.equal(first.counters.live_buffer_bytes,live);
assert.equal((await resident.run()).values.result,9);assert.equal(allocations,allocated);assert.equal(first.values.result,9);resident.close();resident.close();assert.equal(live,0);await assert.rejects(resident.run(),/closed/);
const legacy={feedback:new Map(),constants:[{words:Uint32Array.from([0,4294967295]),type:list,count:2}],steps:[{f:functions[1],args:[{kind:'constant',index:0,count:2}],count:2}],outputs:['result'],ids:new Map([['result',0]]),iterations:1,reason:null};
await engine.prepare(legacy);const complete=await engine.run(legacy);assert.deepEqual(complete.values.result,[1,0]);legacy.constants[0].words.fill(42);await engine.run(legacy);assert.deepEqual(complete.values.result,[1,0],'complete outputs survive subsequent call and caller mutation');legacy.constants[0].words.set([0,4294967295]);
const legacyCall=await engine.capture(legacy);legacy.constants[0].words.fill(99);const a=await legacyCall.run();assert.deepEqual(a.values.result,[1,0]);assert.equal(a.counters.upload_bytes,0);assert.equal(a.counters.readback_bytes,12);assert.equal(a.counters.dispatches,1);const aCopy=[...a.values.result];await legacyCall.run();assert.deepEqual(a.values.result,aCopy);legacyCall.close();assert.equal(live,0);assert.deepEqual(a.values.result,[1,0],'retained output survives close');assert.deepEqual(complete.values.result,[1,0]);assert.equal(headerCopies,0,'owned readback header stripping uses a borrowed subview consumed before return');Uint32Array.prototype.slice=originalSlice;
assert.equal(dispatchCount(p),3);
const overDispatch={...p,iterations:1_000_000,steps:[{f:{graph_required:true,graph:{nodes:[{schedule:{passes:Array(100).fill({})}}]}}}]};
assert.equal(dispatchCount(overDispatch),100);
await assert.rejects(engine.prepare(overDispatch),/dispatch budget/);
const slicePlan=plan([1,3,2,4]);slicePlan.ids.set('filtered',0);
await engine.prepare(slicePlan);const sliceState=await engine.open(slicePlan);await engine.advance(sliceState,slicePlan,1);
const shortSlice=await engine.read(sliceState,slicePlan,{step:'filtered',slice:[99,3]});
assert.deepEqual({value:shortSlice.value,length:shortSlice.length,start:shortSlice.start},{value:[],length:2,start:2});
await assert.rejects(engine.advance(sliceState,overDispatch,1_000_000),/dispatch budget/);
engine.closeSession(sliceState);
console.log('PASS prepared graph/legacy residency, input capture, no repeated allocations, logical extents, owned output, cleanup');console.log('PASS graph capacity, mixed dynamic lengths, iteration buffer reuse, exact counters, empty stages, input nonmutation, resident feedback, alias swaps, capacity and allocation guards');

for(const value of [0,1,16,0xffffffff]) assert.deepEqual(graphCapacity({nodes:[{args:[],capacity:{kind:'fixed',value,args:[]}}],output:{node:0}},[]),{capacities:[value],outputCount:value});
for(const value of [-1,0x100000000,NaN,Infinity,0.5,undefined]) assert.throws(()=>graphCapacity({nodes:[{args:[],capacity:{kind:'fixed',value,args:[]}}],output:{node:0}},[]),/capacity/);

for(const input of [0,2,4,9]) assert.deepEqual(graphCapacity({nodes:[{args:[{param:0}],capacity:{kind:'max',floor:4,args:[0]}}],output:{node:0}},[input]),{capacities:[Math.max(4,input)],outputCount:Math.max(4,input)});
for(const floor of [-1,0x100000000,NaN,Infinity,0.5,null]) assert.throws(()=>graphCapacity({nodes:[{args:[{param:0}],capacity:{kind:'max',floor,args:[0]}}],output:{node:0}},[9]),/capacity/);
assert.throws(()=>graphCapacity({nodes:[{args:[],capacity:{kind:'max',floor:4,args:[]}}],output:{node:0}},[]),/capacity/);

// Direct numeric reads copy while mapped; poison-on-unmap must never leak.
const numericPlan=plan([1,3,2,4]);numericPlan.ids.set('filtered',0);
await engine.prepare(numericPlan);const numericSession=await engine.open(numericPlan);await engine.advance(numericSession,numericPlan,1);
const destination=new Uint32Array([99,99,99,99]);
const numeric=await engine.read(numericSession,numericPlan,{step:'filtered',into:destination});
assert.equal(numeric.count,2);assert.deepEqual(Array.from(destination),[3,4,99,99]);
const shortDestination=new Uint32Array([88]);await assert.rejects(engine.read(numericSession,numericPlan,{step:'filtered',into:shortDestination}),/capacity/);assert.equal(shortDestination[0],88);
await assert.rejects(engine.read(numericSession,numericPlan,{step:'filtered',into:new Float32Array(4)}),/dtype/);
await engine.advance(numericSession,numericPlan,1);assert.deepEqual(Array.from(destination),[3,4,99,99]);engine.closeSession(numericSession);assert.equal(live,0);
legacy.constants[0].words.set([0,4294967295]);const numericLegacy=await engine.open(legacy);await engine.advance(numericLegacy,legacy,1);const legacyDestination=new Uint32Array([99,99,99]);
assert.equal((await engine.read(numericLegacy,legacy,{step:'result',into:legacyDestination})).count,2);assert.deepEqual(Array.from(legacyDestination),[1,0,99]);engine.closeSession(numericLegacy);assert.equal(live,0);
console.log('PASS numeric destination readback, mapped lifetime, graph/legacy lengths, dtype/capacity and tails');

// Cross-session resident copying keeps headers and snapshots on the device.
function copyTarget(capacity){return {inputs:new Map([['xs',{index:0,type:list,count:capacity}]]),feedback:new Map(),constants:[{words:new Uint32Array(capacity),type:list,count:capacity}],steps:[{f:functions[1],args:[{kind:'constant',index:0,count:capacity}],count:capacity}],outputs:['result'],ids:new Map([['result',0]]),iterations:1,reason:null};}
const producerPlan=plan([1,3,2,4]);producerPlan.ids.set('filtered',0);
const consumerPlan=copyTarget(4),smallConsumerPlan=copyTarget(2);
await engine.prepare(producerPlan);await engine.prepare(consumerPlan);await engine.prepare(smallConsumerPlan);
const producer=await engine.open(producerPlan),consumer=await engine.open(consumerPlan),smallConsumer=await engine.open(smallConsumerPlan);
await assert.rejects(engine.copyFrom(consumer,consumerPlan,'xs',producer,producerPlan,0),/iteration/);
await engine.advance(producer,producerPlan,1);
const transferred=await engine.copyFrom(consumer,consumerPlan,'xs',producer,producerPlan,0);
assert.deepEqual(transferred.counters,{upload_bytes:0,readback_bytes:0,resident_copy_bytes:20});
await assert.rejects(engine.copyFrom(smallConsumer,smallConsumerPlan,'xs',producer,producerPlan,0),/capacity/);
await assert.rejects(engine.copyFrom(consumer,consumerPlan,'missing',producer,producerPlan,0),/input/);
await assert.rejects(engine.copyFrom(consumer,consumerPlan,'xs',producer,producerPlan,2),/type/);
engine.closeSession(producer);await engine.advance(consumer,consumerPlan,1);
assert.deepEqual((await engine.read(consumer,consumerPlan,{outputs:['result']})).values.result,[4,5]);
await engine.advance(smallConsumer,smallConsumerPlan,1);assert.deepEqual((await engine.read(smallConsumer,smallConsumerPlan,{outputs:['result']})).values.result,[1,1]);
await assert.rejects(engine.copyFrom(consumer,consumerPlan,'xs',producer,producerPlan,0),/closed/);
engine.closeSession(consumer);engine.closeSession(smallConsumer);assert.equal(live,0);
const feedbackPlan=plan([9,10,11,12]);feedbackPlan.feedback.set('xs',1);feedbackPlan.inputs.set('xs',{index:0,type:list,count:4});
const feedback=await engine.open(feedbackPlan),producer2=await engine.open(producerPlan);await engine.advance(producer2,producerPlan,1);await engine.advance(feedback,feedbackPlan,1);
await engine.copyFrom(feedback,feedbackPlan,'xs',producer2,producerPlan,0);await engine.advance(feedback,feedbackPlan,1);
assert.equal((await engine.read(feedback,feedbackPlan,{outputs:['result']})).values.result,9);
engine.closeSession(producer2);engine.closeSession(feedback);assert.equal(live,0);
console.log('PASS resident List composition, smaller logical extents, feedback, source-close snapshots and rejection boundaries');

const vectorList={kind:'list',element:{kind:'vector',size:3,element:word}};
const identityVector={graph_required:true,result:vectorList,graph:{nodes:[],output:{param:0}}};
const vectorPlan=words=>({inputs:new Map([['xs',{index:0,type:vectorList,count:2}]]),feedback:new Map(),constants:[{words:Uint32Array.from(words),type:vectorList,count:2}],steps:[{f:identityVector,args:[{kind:'constant',index:0,count:2}],count:2}],outputs:['result'],ids:new Map([['result',0]]),iterations:1,reason:null});
const vp=vectorPlan([1,2,3,4,5,6]),vq=vectorPlan([0,0,0,0,0,0]);await engine.prepare(vp);await engine.prepare(vq);const vs=await engine.open(vp),vt=await engine.open(vq);await engine.advance(vs,vp,1);
assert.equal((await engine.copyFrom(vt,vq,'xs',vs,vp,0)).counters.resident_copy_bytes,28);await engine.advance(vt,vq,1);assert.deepEqual(Array.from(new Uint32Array(engine.view(vt,vq,0).buffer.data)),[2,1,2,3,4,5,6]);engine.closeSession(vs);engine.closeSession(vt);assert.equal(live,0);
console.log('PASS resident vector stride and identity-input aliases');

const emptyNamePlan={inputs:new Map([['',{index:0,type:list,count:2}]]),feedback:new Map([['',0]]),constants:[{words:Uint32Array.of(0,1),type:list,count:2}],steps:[{f:functions[1],args:[{kind:'constant',index:0,input:'',count:2}],count:2}],outputs:['result'],ids:new Map([['result',0]]),iterations:3,reason:null};
await engine.prepare(emptyNamePlan);assert.deepEqual((await engine.run(emptyNamePlan)).values.result,[3,4]);assert.equal(live,0);
console.log('PASS empty named input feedback retains complete-call bank routing');
engine.close();

// Explicit profiling follows actual allocation owners, including readback scratch
// and concurrent residents. Aliased bindings do not invent resource identities.
assert.equal(engine.allocationTrace(),null);
assert.throws(()=>createDevice({...engineOptions,profileAllocations:1}),/profileAllocations/);
peak=0;
const profiled=createDevice({...engineOptions,profileAllocations:true});
const profilePlan=plan([1,3,2,4]);await profiled.prepare(profilePlan);
const residentOne=await profiled.open(profilePlan),residentTwo=await profiled.open(profilePlan);
await profiled.advance(residentOne,profilePlan,1);
assert.equal((await profiled.read(residentOne,profilePlan,{outputs:['result']})).values.result,9);
const beforeClose=profiled.allocationTrace();assert.equal(beforeClose.valid,true);assert.equal(beforeClose.closed,false);
const untouched=beforeClose.events[0].bytes;beforeClose.events[0].bytes=0;beforeClose.events.length=0;
assert.equal(profiled.allocationTrace().events[0].bytes,untouched);
profiled.closeSession(residentOne);profiled.closeSession(residentOne);profiled.closeSession(residentTwo);profiled.close();
const allocationTrace=profiled.allocationTrace();assert.equal(allocationTrace.valid,true);assert.equal(allocationTrace.closed,true);
const activeAllocations=new Map(),created=new Set(),owners=new Set();let tracedLive=0,tracedPeak=0,previous=BigInt(allocationTrace.start_ns);
for(const event of allocationTrace.events){
 assert.ok(BigInt(event.ns)>=previous);previous=BigInt(event.ns);owners.add(event.owner);
 assert.deepEqual(Object.keys(event).sort(),['bytes','id','kind','ns','owner','region']);
 if(event.kind==='allocate'){
  assert.equal(created.has(event.id),false);created.add(event.id);activeAllocations.set(event.id,event.bytes);tracedLive+=event.bytes;tracedPeak=Math.max(tracedPeak,tracedLive);
 }else{
  assert.equal(activeAllocations.get(event.id),event.bytes);tracedLive-=event.bytes;activeAllocations.delete(event.id);
 }
}
assert.equal(owners.size,2);assert.equal(activeAllocations.size,0);assert.equal(tracedLive,0);assert.equal(tracedPeak,peak);assert.ok(BigInt(allocationTrace.end_ns)>=previous);assert.equal(live,0);
const failedTrace=createDevice({...engineOptions,profileAllocations:true,MAX_BYTES:70});await failedTrace.prepare(over);
await assert.rejects(failedTrace.run(over),/buffer limits/);failedTrace.close();
assert.equal(failedTrace.allocationTrace().events.filter(e=>e.kind==='allocate').length,failedTrace.allocationTrace().events.filter(e=>e.kind==='release').length);assert.equal(live,0);
const overflowTrace=createDevice({...engineOptions,profileAllocations:true});await overflowTrace.prepare(profilePlan);
for(let i=0;i<60;i++)assert.equal((await overflowTrace.run(profilePlan)).values.result,9);
overflowTrace.close();assert.equal(overflowTrace.allocationTrace().valid,false);assert.match(overflowTrace.allocationTrace().error,/budget/);assert.ok(overflowTrace.allocationTrace().events.length<=512);assert.equal(live,0);
console.log('PASS bounded opt-in allocation owners, concurrent lifetimes, scratch, exact logical peaks, detached trace, failure cleanup and overflow without execution failure');

// Even a hostile host clock error cannot turn optional profiling into a source
// failure. Only plain bounded failure text is retained.
const savedPerformance=globalThis.performance;let profileTicks=0;
try{
 Object.defineProperty(globalThis,'performance',{configurable:true,value:{now(){if(profileTicks++===0)return 0;throw {get message(){throw Error('error getter')}};}}});
 const brokenClock=createDevice({...engineOptions,profileAllocations:true});await brokenClock.prepare(profilePlan);
 assert.equal((await brokenClock.run(profilePlan)).values.result,9);brokenClock.close();assert.equal(brokenClock.allocationTrace().valid,false);assert.equal(live,0);
}finally{Object.defineProperty(globalThis,'performance',{configurable:true,value:savedPerformance});}
console.log('PASS allocation-observer failures cannot change requested execution');
