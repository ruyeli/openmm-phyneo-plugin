"""Continue a stopped hexane NVT run with all-mixed real FFT, 0.5 fs.

Usage: python continue_md.py JOB_DIRECTORY [additional_ps]
Default: finish the original physical-time target, not the original step count.
The newest recognized restart.chk is selected, or PHYNEO_SOURCE_RUN overrides it.
Precision conversion uses a separate original-implementation checkpoint reader.
"""
import argparse
import ctypes
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import uuid

os.environ['PHYNEO_PRECISION']='mixed'
sys.dont_write_bytecode=True
import run_hexane_md_pme as md

DT_PS=0.0005
INTERVAL=2000  # 1 ps; DCD/checkpoint/thermodynamic reporting
OLD_CUDA='469d3b9db8197a9f35d400d5f5b6b94c723357be9c006e0c1141cf60b3f2761f'
OLD_NATIVE='de7fbd6655d238ea22f521c6ac6779624f137b9a435895dbaa9b5c5145fffa37'
NEW_CUDA=md.previous.CUDA_SHA256
NEW_NATIVE=md.DISPERSION_SHA256


def import_runtime():
    # A copied CUDA platform library must be loaded before dependent plugins,
    # so dlopen does not also load a second copy from their conda RPATH.
    global _platform_handle
    platform=md.previous.CUDA_DIR/'libOpenMMCUDA.so'
    installed=Path(sys.prefix)/'lib/plugins/libOpenMMCUDA.so'
    if md.previous.sha256(platform)!=md.previous.sha256(installed):
        raise ValueError('Copied CUDA platform differs from installed OpenMM')
    _platform_handle=ctypes.CDLL(str(platform),mode=ctypes.RTLD_GLOBAL)
    runtime=md.previous.import_corrected_plugin()
    loaded={Path(line.split()[-1]).resolve() for line in Path('/proc/self/maps').read_text().splitlines()
            if 'libOpenMMCUDA.so' in line}
    if loaded!={platform.resolve()}:raise ValueError(f'Duplicate/unexpected CUDA platforms: {loaded}')
    return runtime


def atomic_write(path,data):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def save_json(path,data):
    atomic_write(path,(json.dumps(data,indent=2,allow_nan=False)+'\n').encode())


def library(old,name):
    matches=[(Path(p),h) for p,h in old['libraries'].items() if Path(p).name==name]
    if len(matches)!=1:
        raise ValueError(f'Cannot uniquely identify source {name}')
    return matches[0]


def validate_source(old,job_dir):
    expected=dict(ensemble='nvt',xml_sha256=md.XML_SHA256,cutoff_nm=md.previous.CUTOFF_NM,
        polarization='mutual',mutual_target=md.previous.MUTUAL_EPSILON,
        mutual_max_iterations=1000,friction_per_ps=1,
        native_scales={k:md.previous.NATIVE_SCALES for k in ('m','p','d')})
    for k,v in expected.items():
        if old.get(k)!=v:raise ValueError(f'Unsupported source {k}: {old.get(k)!r}')
    if old['precision'] not in ('double','mixed') or old['timestep_fs'] not in (0.5,1.0):
        raise ValueError('Unsupported source precision/timestep')
    temperature=float(old['temperature_K'])
    if not math.isfinite(temperature) or temperature<=0:raise ValueError('Invalid temperature')
    if os.environ.get('PHYNEO_EXPECT_TEMPERATURE') and temperature!=float(os.environ['PHYNEO_EXPECT_TEMPERATURE']):
        raise ValueError('Source temperature does not match this submission script')
    pdb=Path(old['input_pdb']).resolve()
    if pdb.parent!=job_dir:raise ValueError('Source topology belongs to another job directory')
    if md.previous.sha256(pdb)!=old['input_sha256']:raise ValueError('Source topology PDB changed')
    if library(old,'libPhyNEOPluginCUDA.so')[1] not in (OLD_CUDA,NEW_CUDA):
        raise ValueError('Unrecognized source electrostatic library')
    if library(old,'libNativeDispersion.so')[1] not in (OLD_NATIVE,NEW_NATIVE):
        raise ValueError('Unrecognized source dispersion library')


def select_source(job_dir):
    override=os.environ.get('PHYNEO_SOURCE_RUN')
    if override:
        source=Path(override).expanduser().resolve()
        old=json.loads((source/'run.json').read_text());validate_source(old,job_dir)
        return source,old
    candidates=[]
    rejected=[]
    for directory in job_dir.iterdir():
        if not directory.is_dir() or not (directory/'restart.chk').is_file() or not (directory/'run.json').is_file():
            continue
        try:
            old=json.loads((directory/'run.json').read_text())
            if old.get('production_continuation') is False:continue
            validate_source(old,job_dir)
            candidates.append(((directory/'restart.chk').stat().st_mtime_ns,directory,old))
        except (ValueError,KeyError,OSError) as e:rejected.append(f'{directory.name}: {e}')
    if not candidates:raise ValueError('No recognized source checkpoint. '+ '; '.join(rejected))
    _,source,old=max(candidates,key=lambda item:(item[0],item[1].name))
    return source,old


def build(old,mm,app,unit,plugin,np,native_library):
    pdb=app.PDBFile(old['input_pdb'])
    box=np.asarray(pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    md.previous.validate_hexane(pdb.topology,box,np)
    if not np.allclose(box,np.diag(np.diag(box)),atol=1e-12,rtol=0):
        raise ValueError('Only orthorhombic NVT is supported')
    system,native=md.previous.build_system(pdb,mm,app,unit,plugin)
    dispersion=md.add_dispersion(system,box,mm,unit,np,library_path=native_library)
    if system.getNumParticles()!=old['atoms'] or dispersion!=old['dispersion']:
        raise ValueError('Rebuilt System differs from checkpoint model')
    return pdb,box,system,native,dispersion


def snapshot(context,unit,np):
    state=context.getState(getPositions=True,getVelocities=True,getEnergy=True,getForces=True,getParameters=True)
    x=state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    v=state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)
    f=state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    box=np.asarray(state.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    e=state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    ke=state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
    if not all(np.isfinite(a).all() for a in (x,v,f,box,np.array([e,ke]))):
        raise RuntimeError('Nonfinite checkpoint/simulation state')
    return state,dict(step=state.getStepCount(),time_ps=state.getTime().value_in_unit(unit.picosecond),
        energy_kj_mol=float(e),kinetic_kj_mol=float(ke),
        max_force_kj_mol_nm=float(np.max(np.linalg.norm(f,axis=1))),box_nm=box.tolist())


def export_checkpoint(output):
    """Internal child process: original precision, original binaries, no MD."""
    old=json.loads((output/'source_run.json').read_text())
    md.verify_installation()
    for path,expected in old['libraries'].items():
        if md.previous.sha256(path)!=expected:raise ValueError(f'Source library changed: {path}')
    cuda,cuda_hash=library(old,'libPhyNEOPluginCUDA.so')
    native_library,_=library(old,'libNativeDispersion.so')
    md.previous.CUDA_DIR=cuda.parent;md.previous.CUDA_SHA256=cuda_hash
    md.previous.PRECISION=old['precision']
    mm,app,unit,plugin,np,_=import_runtime()
    if mm.__version__!=old['openmm']:raise ValueError('Checkpoint OpenMM version mismatch')
    pdb,box,system,native,_=build(old,mm,app,unit,plugin,np,native_library)
    integrator=mm.LangevinMiddleIntegrator(old['temperature_K']*unit.kelvin,
        old['friction_per_ps']/unit.picosecond,old['timestep_fs']/1000*unit.picosecond)
    integrator.setRandomNumberSeed(old['seed'])
    context=mm.Context(system,integrator,mm.Platform.getPlatformByName('CUDA'),md.previous.cuda_properties())
    context.loadCheckpoint((output/'source_checkpoint.chk').read_bytes())
    state,details=snapshot(context,unit,np)
    if not np.allclose(details['box_nm'],box,atol=1e-10,rtol=0):raise ValueError('Source NVT box changed')
    if list(native.getPMEParametersInContext(context))!=old['actual_electrostatic_pme']:
        raise ValueError('Source PME parameters changed')
    atomic_write(output/'source_state.xml',mm.XmlSerializer.serialize(state).encode())
    save_json(output/'checkpoint_export.json',details)
    print('Exported checkpoint:',json.dumps(details),flush=True)


def remaining_steps(start_time,target_time):
    n=(Decimal(str(target_time))-Decimal(str(start_time)))/Decimal('0.0005')
    # Ignore only accumulated floating-point time error close to a whole step.
    nearest=n.to_integral_value()
    return int(nearest if abs(n-nearest)<Decimal('0.0001') else n.to_integral_value(rounding=ROUND_CEILING))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job_directory',type=Path)
    parser.add_argument('additional_ps',nargs='?',type=Decimal)
    args=parser.parse_args(argv)
    if args.additional_ps is not None and (not args.additional_ps.is_finite() or args.additional_ps<=0):
        parser.error('additional_ps must be finite and positive')
    job_dir=args.job_directory.expanduser().resolve()
    source,old=select_source(job_dir)
    checkpoint_path=source/'restart.chk'
    checkpoint=checkpoint_path.read_bytes()
    source_hash=hashlib.sha256(checkpoint).hexdigest()
    if md.previous.sha256(checkpoint_path)!=source_hash:raise RuntimeError('Source checkpoint is changing')
    md.verify_installation()
    output_parent=Path(os.environ.get('PHYNEO_OUTPUT_DIR',str(job_dir))).resolve()
    output=output_parent/f'{Path(old["input_pdb"]).stem}_mixed_realfft_0p5fs_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}'
    output.mkdir(parents=True,exist_ok=False)
    atomic_write(output/'source_checkpoint.chk',checkpoint)
    save_json(output/'source_run.json',old)
    report=dict(old)
    for key in ('initial','final','minimized','error','completed_steps','continuation_steps'):
        report.pop(key,None)
    report.update(status='initializing',source_run=str(source),source_checkpoint_sha256=source_hash,
        source_manifest_sha256=md.previous.sha256(source/'run.json'),output_directory=str(output),
        precision='mixed',timestep_fs=0.5,production_continuation=os.environ.get('PHYNEO_RESTART_VALIDATION')!='1',
        minimization_max_iterations=0,velocities_reassigned=False,
        dispersion_fft='float R2C/C2R',electrostatic_fft='float R2C/C2R',
        report_interval_steps=INTERVAL,report_interval_ps=1.0,runner_sha256=md.previous.sha256(__file__),
        validation_caveat='Experimental mixed implementation; box-history and small energy-difference accuracy not established')
    save_json(output/'run.json',report)
    stop=[]
    def stopping(signum,frame):stop.append(signum)
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):signal.signal(sig,stopping)
    simulation=None
    print(f'Source: {source}\nOutputs: {output}',flush=True)
    try:
        direct=(old['precision']=='mixed' and old['timestep_fs']==0.5 and
                library(old,'libPhyNEOPluginCUDA.so')[1]==NEW_CUDA and
                library(old,'libNativeDispersion.so')[1]==NEW_NATIVE)
        if not direct:
            with (output/'checkpoint_export.log').open('w') as log:
                subprocess.run([sys.executable,'-u','-B',str(Path(__file__).resolve()),'_export',str(output)],
                    stdout=log,stderr=subprocess.STDOUT,check=True)
        mm,app,unit,plugin,np,libraries=import_runtime()
        if mm.__version__!=old['openmm']:raise ValueError('Source OpenMM version mismatch')
        pdb,box,system,native,dispersion=build(old,mm,app,unit,plugin,np,md.LIBRARY)
        seed=old['seed'] if direct else secrets.randbelow(2147483646)+1
        integrator=mm.LangevinMiddleIntegrator(old['temperature_K']*unit.kelvin,
            old['friction_per_ps']/unit.picosecond,DT_PS*unit.picosecond)
        integrator.setRandomNumberSeed(seed)
        simulation=app.Simulation(pdb.topology,system,integrator,mm.Platform.getPlatformByName('CUDA'),md.previous.cuda_properties())
        if direct:
            simulation.context.loadCheckpoint(checkpoint)
            report.update(restart_method='compatible mixed binary checkpoint',thermostat_rng_restored=True)
        else:
            state=mm.XmlSerializer.deserialize((output/'source_state.xml').read_text())
            simulation.context.setState(state)
            simulation.context.setStepCount(0)  # segment-local numbering, physical time retained
            restored=simulation.context.getState(getPositions=True,getVelocities=True)
            dx=np.max(np.abs(restored.getPositions(asNumpy=True).value_in_unit(unit.nanometer)-state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)))
            first_dx=float(dx)
            if dx>1e-10:
                # OpenMM 8.5.1 setPositions immediately reorders/wraps molecules
                # in FP32 in mixed mode, leaving a small image-translation
                # rounding error. Upload again after that first reorder; the
                # atom order is now stable, and corrected coordinates survive.
                # Do not relax the transfer tolerance or alter the input state.
                simulation.context.setPositions(state.getPositions())
                restored=simulation.context.getState(getPositions=True,getVelocities=True)
                dx=np.max(np.abs(restored.getPositions(asNumpy=True).value_in_unit(unit.nanometer)-state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)))
            dv=np.max(np.abs(restored.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)-state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)))
            if dx>1e-10 or dv>1e-10:raise ValueError(f'State transfer failed: dx={dx}, dv={dv}')
            report.update(restart_method='original checkpoint -> original Context -> physical State -> mixed Context',
                thermostat_rng_restored=False,position_transfer_max_nm=float(dx),velocity_transfer_max_nm_ps=float(dv),
                initial_reorder_roundoff_nm=first_dx,positions_reuploaded_after_initial_reorder=first_dx>1e-10,
                source_checkpoint_state=json.loads((output/'checkpoint_export.json').read_text()),
                velocity_convention='Stored LangevinMiddle half-step velocities copied unchanged; no resampling/rescaling')
        if abs(integrator.getStepSize().value_in_unit(unit.picosecond)-DT_PS)>1e-15:
            raise ValueError('Integrator is not using 0.5 fs')
        if list(native.getPMEParametersInContext(simulation.context))!=old['actual_electrostatic_pme']:
            raise ValueError('PME grid changed')
        state,initial=snapshot(simulation.context,unit,np)
        if md.previous.sha256(checkpoint_path)!=source_hash:
            raise RuntimeError('Source checkpoint changed during setup; refusing concurrent restart')
        if not np.allclose(initial['box_nm'],box,atol=1e-10,rtol=0):raise ValueError('NVT box differs from source')
        start_time=initial['time_ps'];start_step=simulation.currentStep
        original_target=float(old.get('target_time_ps',old.get('actual_length_ps',old['steps']*old['timestep_fs']/1000)))
        target_time=original_target if args.additional_ps is None else float(Decimal(str(start_time))+args.additional_ps)
        steps=remaining_steps(start_time,target_time)
        if steps<=0:raise ValueError('Target time already reached; specify additional_ps')
        target_step=start_step+steps
        libraries[str(md.LIBRARY)]=md.previous.sha256(md.LIBRARY)
        report.update(status='running',libraries=libraries,seed=seed,dispersion=dispersion,
            actual_electrostatic_pme=list(native.getPMEParametersInContext(simulation.context)),
            start_time_ps=start_time,start_step=start_step,target_time_ps=target_time,
            target_total_steps=target_step,steps=steps,requested_length_ps=steps*DT_PS,
            actual_length_ps=steps*DT_PS,original_target_time_ps=original_target,
            initial=initial,completed_steps=start_step,continuation_steps=0,
            dcd_time_convention='New segment, 1 ps frame spacing; absolute time = start_time_ps + segment elapsed time')
        if not direct:
            report['initial_energy_change_kj_mol']=initial['energy_kj_mol']-report['source_checkpoint_state']['energy_kj_mol']
        def checkpoint_now():
            current=output/'restart.chk'
            new=simulation.context.createCheckpoint()
            if current.exists() and report.get('last_checkpoint_step')!=simulation.currentStep:
                atomic_write(output/'restart.previous.chk',current.read_bytes())
            atomic_write(current,new)
            report['last_checkpoint_step']=simulation.currentStep
        class Checkpoints(app.CheckpointReporter):
            def report(self,sim,state):
                checkpoint_now()
                report.update(completed_steps=sim.currentStep,continuation_steps=sim.currentStep-start_step,
                    checkpoint_time_ps=sim.context.getTime().value_in_unit(unit.picosecond))
                save_json(output/'run.json',report)
        checkpoint_now()
        atomic_write(output/'initial_state.xml',mm.XmlSerializer.serialize(state).encode())
        save_json(output/'run.json',report)
        simulation.reporters.append(app.DCDReporter(str(output/'trajectory.dcd'),INTERVAL))
        simulation.reporters.append(app.StateDataReporter(str(output/'thermodynamics.csv'),INTERVAL,
            step=True,time=True,potentialEnergy=True,kineticEnergy=True,totalEnergy=True,
            temperature=True,volume=True,density=True,speed=True))
        simulation.reporters.append(Checkpoints(str(output/'restart.chk'),INTERVAL))
        print(f'CUDA mixed / all real FFT / 0.5 fs / {old["temperature_K"]} K NVT. '
              f'Start {start_time:.9f} ps; target {target_time:g} ps; {steps} additional steps. '
              'No minimization or velocity reseeding.',flush=True)
        while simulation.currentStep<target_step and not stop:
            simulation.step(min(INTERVAL,target_step-simulation.currentStep))
        final_state,report['final']=snapshot(simulation.context,unit,np)
        checkpoint_now()
        atomic_write(output/'final_state.xml',mm.XmlSerializer.serialize(final_state).encode())
        report.update(status='complete' if simulation.currentStep>=target_step else 'interrupted',stop_signals=stop)
    except Exception as exc:
        report.update(status='failed',error=str(exc))
        raise
    finally:
        if simulation is not None:
            report['completed_steps']=simulation.currentStep
            report['continuation_steps']=simulation.currentStep-report.get('start_step',simulation.currentStep)
        report['source_checkpoint_unchanged']=md.previous.sha256(checkpoint_path)==source_hash
        save_json(output/'run.json',report)
    print(f'{report["status"]}: {report["continuation_steps"]} steps; saved {output}',flush=True)
    return output


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='_export':export_checkpoint(Path(sys.argv[2]))
    else:main()
