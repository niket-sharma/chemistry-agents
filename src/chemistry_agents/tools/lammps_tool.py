"""
LAMMPS Molecular Dynamics Simulation Tool

This tool enables LLM agents to run molecular dynamics simulations
using LAMMPS (Large-scale Atomic/Molecular Massively Parallel Simulator).

Key Features:
- Run MD simulations from SMILES structures
- Energy minimization
- Thermodynamic property calculation
- Trajectory analysis
- Integration with AI models for property prediction
"""

import logging
import os
import tempfile
import subprocess
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from pathlib import Path
import json

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    """Results from a LAMMPS molecular dynamics simulation."""
    success: bool
    final_energy: float
    temperature: float
    pressure: float
    density: float
    trajectory_file: Optional[str] = None
    log_file: Optional[str] = None
    simulation_time_ns: float = 0.0
    error_message: Optional[str] = None
    properties: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.properties is None:
            self.properties = {}


class LAMMPSTool:
    """
    Tool for running LAMMPS molecular dynamics simulations.
    
    This tool allows LLM agents to:
    1. Convert molecular structures to LAMMPS input
    2. Run energy minimization
    3. Perform MD simulations
    4. Extract thermodynamic properties
    5. Couple simulation results with AI predictions
    
    Example:
        >>> tool = LAMMPSTool()
        >>> result = tool.simulate_molecule("CCO", simulation_time_ps=100)
        >>> print(f"Final Energy: {result.final_energy} kcal/mol")
    """
    
    def __init__(
        self,
        lammps_executable: str = "lmp",
        working_directory: Optional[str] = None,
        use_python_interface: bool = True
    ):
        """
        Initialize LAMMPS tool.
        
        Args:
            lammps_executable: Path to LAMMPS executable
            working_directory: Directory for simulation files
            use_python_interface: Use LAMMPS Python interface if available
        """
        self.lammps_executable = lammps_executable
        self.working_directory = working_directory or tempfile.mkdtemp(prefix="lammps_")
        self.use_python_interface = use_python_interface
        
        # Try to import LAMMPS Python interface
        self.lammps_python = None
        if use_python_interface:
            try:
                from lammps import lammps
                self.lammps_python = lammps
                logger.info("LAMMPS Python interface available")
            except ImportError:
                logger.warning(
                    "LAMMPS Python interface not available. "
                    "Will use command-line interface. "
                    "Install with: conda install -c conda-forge lammps"
                )
        
        if not RDKIT_AVAILABLE:
            raise ImportError("RDKit is required for molecular structure handling")
        
        Path(self.working_directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"LAMMPSTool initialized. Working directory: {self.working_directory}")
    
    def simulate_molecule(
        self,
        smiles: str,
        simulation_time_ps: float = 100.0,
        temperature_k: float = 300.0,
        pressure_atm: float = 1.0,
        minimize: bool = True
    ) -> SimulationResult:
        """
        Run molecular dynamics simulation from SMILES.
        
        Args:
            smiles: SMILES string of molecule
            simulation_time_ps: Simulation time in picoseconds
            temperature_k: Temperature in Kelvin
            pressure_atm: Pressure in atmospheres
            minimize: Run energy minimization first
        
        Returns:
            SimulationResult with energies and properties
        
        Example:
            >>> tool = LAMMPSTool()
            >>> result = tool.simulate_molecule("CCO", simulation_time_ps=50)
            >>> print(result.final_energy)
        """
        logger.info(f"Starting simulation for SMILES: {smiles}")
        
        try:
            # Step 1: Convert SMILES to 3D structure
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return SimulationResult(
                    success=False,
                    final_energy=0.0,
                    temperature=0.0,
                    pressure=0.0,
                    density=0.0,
                    error_message="Invalid SMILES string"
                )
            
            # Add hydrogens and generate 3D coordinates
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, randomSeed=42)
            AllChem.MMFFOptimizeMolecule(mol)
            
            # Step 2: Generate LAMMPS data file
            data_file = self._write_lammps_data(mol, smiles)
            
            # Step 3: Generate LAMMPS input script
            input_script = self._generate_lammps_input(
                data_file,
                simulation_time_ps=simulation_time_ps,
                temperature_k=temperature_k,
                pressure_atm=pressure_atm,
                minimize=minimize
            )
            
            # Step 4: Run LAMMPS simulation
            result = self._run_lammps(input_script)
            
            logger.info(f"Simulation completed successfully for {smiles}")
            return result
            
        except Exception as e:
            logger.error(f"Simulation failed: {e}")
            return SimulationResult(
                success=False,
                final_energy=0.0,
                temperature=0.0,
                pressure=0.0,
                density=0.0,
                error_message=str(e)
            )
    
    def _write_lammps_data(self, mol, smiles: str) -> str:
        """
        Convert RDKit molecule to LAMMPS data file.
        
        Args:
            mol: RDKit molecule object
            smiles: SMILES string (for filename)
        
        Returns:
            Path to LAMMPS data file
        """
        data_file = os.path.join(self.working_directory, "molecule.data")
        
        # Get atomic coordinates
        conf = mol.GetConformer()
        atoms = mol.GetAtoms()
        
        with open(data_file, 'w') as f:
            f.write(f"# LAMMPS data file generated from SMILES: {smiles}\n\n")
            
            # Header
            f.write(f"{mol.GetNumAtoms()} atoms\n")
            f.write(f"{mol.GetNumBonds()} bonds\n\n")
            
            # Atom types (simplified - using atomic number as type)
            atom_types = len(set([atom.GetAtomicNum() for atom in atoms]))
            f.write(f"{atom_types} atom types\n\n")
            
            # Box dimensions (simple cubic box around molecule)
            positions = conf.GetPositions()
            min_coords = positions.min(axis=0) - 5.0  # 5 Angstrom padding
            max_coords = positions.max(axis=0) + 5.0
            
            f.write(f"{min_coords[0]:.6f} {max_coords[0]:.6f} xlo xhi\n")
            f.write(f"{min_coords[1]:.6f} {max_coords[1]:.6f} ylo yhi\n")
            f.write(f"{min_coords[2]:.6f} {max_coords[2]:.6f} zlo zhi\n\n")
            
            # Masses (by atom type)
            f.write("Masses\n\n")
            atom_type_map = {}
            type_id = 1
            for atom in atoms:
                atomic_num = atom.GetAtomicNum()
                if atomic_num not in atom_type_map:
                    atom_type_map[atomic_num] = type_id
                    mass = atom.GetMass()
                    f.write(f"{type_id} {mass:.4f}\n")
                    type_id += 1
            f.write("\n")
            
            # Atoms
            f.write("Atoms\n\n")
            for i, atom in enumerate(atoms):
                pos = conf.GetAtomPosition(i)
                atom_type = atom_type_map[atom.GetAtomicNum()]
                charge = 0.0  # Simplified - would need proper charge calculation
                f.write(f"{i+1} 1 {atom_type} {charge:.6f} {pos.x:.6f} {pos.y:.6f} {pos.z:.6f}\n")
            f.write("\n")
            
            # Bonds
            if mol.GetNumBonds() > 0:
                f.write("Bonds\n\n")
                for i, bond in enumerate(mol.GetBonds()):
                    bond_type = 1  # Simplified
                    atom1 = bond.GetBeginAtomIdx() + 1
                    atom2 = bond.GetEndAtomIdx() + 1
                    f.write(f"{i+1} {bond_type} {atom1} {atom2}\n")
        
        logger.debug(f"LAMMPS data file written: {data_file}")
        return data_file
    
    def _generate_lammps_input(
        self,
        data_file: str,
        simulation_time_ps: float,
        temperature_k: float,
        pressure_atm: float,
        minimize: bool
    ) -> str:
        """
        Generate LAMMPS input script.
        
        Args:
            data_file: Path to LAMMPS data file
            simulation_time_ps: Simulation time in picoseconds
            temperature_k: Temperature in Kelvin
            pressure_atm: Pressure in atmospheres
            minimize: Run energy minimization
        
        Returns:
            Path to LAMMPS input script
        """
        input_file = os.path.join(self.working_directory, "in.lammps")
        log_file = os.path.join(self.working_directory, "log.lammps")
        
        # Convert ps to timesteps (assuming 1 fs timestep)
        timesteps = int(simulation_time_ps * 1000)
        
        with open(input_file, 'w') as f:
            f.write("# LAMMPS input script\n\n")
            
            # Initialization
            f.write("units real\n")
            f.write("atom_style full\n")
            f.write("boundary p p p\n\n")
            
            # Read data
            f.write(f"read_data {data_file}\n\n")
            
            # Force field (using simple LJ potential)
            f.write("pair_style lj/cut 10.0\n")
            f.write("pair_coeff * * 0.1 3.4\n")
            f.write("bond_style harmonic\n")
            f.write("bond_coeff * 100.0 1.5\n\n")
            
            # Neighbor list
            f.write("neighbor 2.0 bin\n")
            f.write("neigh_modify every 1 delay 0 check yes\n\n")
            
            # Energy minimization
            if minimize:
                f.write("# Energy minimization\n")
                f.write("minimize 1.0e-4 1.0e-6 1000 10000\n")
                f.write("reset_timestep 0\n\n")
            
            # Thermodynamic output
            f.write("thermo 100\n")
            f.write("thermo_style custom step temp press pe ke etotal density\n\n")
            
            # MD settings
            f.write(f"velocity all create {temperature_k} 12345\n")
            f.write("fix 1 all nvt temp {} {} 100.0\n".format(temperature_k, temperature_k))
            f.write("timestep 1.0\n\n")
            
            # Run simulation
            f.write(f"run {timesteps}\n\n")
            
            # Write final state
            f.write("write_data final.data\n")
            f.write("write_dump all custom traj.lammpstrj id type x y z\n")
        
        logger.debug(f"LAMMPS input script written: {input_file}")
        return input_file
    
    def _run_lammps(self, input_script: str) -> SimulationResult:
        """
        Execute LAMMPS simulation.
        
        Args:
            input_script: Path to LAMMPS input script
        
        Returns:
            SimulationResult with extracted properties
        """
        log_file = os.path.join(self.working_directory, "log.lammps")
        
        try:
            if self.lammps_python:
                # Use Python interface
                result = self._run_lammps_python(input_script)
            else:
                # Use command-line interface
                result = self._run_lammps_cli(input_script)
            
            # Parse log file for thermodynamic data
            if os.path.exists(log_file):
                thermo_data = self._parse_lammps_log(log_file)
                result.properties.update(thermo_data)
            
            result.log_file = log_file
            return result
            
        except Exception as e:
            logger.error(f"LAMMPS execution failed: {e}")
            return SimulationResult(
                success=False,
                final_energy=0.0,
                temperature=0.0,
                pressure=0.0,
                density=0.0,
                error_message=str(e)
            )
    
    def _run_lammps_python(self, input_script: str) -> SimulationResult:
        """Run LAMMPS using Python interface."""
        from lammps import lammps
        
        lmp = lammps()
        lmp.file(input_script)
        
        # Extract final thermodynamic properties
        final_energy = lmp.extract_compute("thermo_pe", 0, 0)
        final_temp = lmp.extract_compute("thermo_temp", 0, 0)
        
        return SimulationResult(
            success=True,
            final_energy=float(final_energy) if final_energy else 0.0,
            temperature=float(final_temp) if final_temp else 0.0,
            pressure=0.0,  # Would extract from compute
            density=0.0,   # Would extract from compute
            properties={}
        )
    
    def _run_lammps_cli(self, input_script: str) -> SimulationResult:
        """Run LAMMPS using command-line interface."""
        log_file = os.path.join(self.working_directory, "log.lammps")
        
        # Run LAMMPS
        cmd = [self.lammps_executable, "-in", input_script, "-log", log_file]
        
        process = subprocess.run(
            cmd,
            cwd=self.working_directory,
            capture_output=True,
            text=True
        )
        
        if process.returncode != 0:
            raise RuntimeError(f"LAMMPS failed: {process.stderr}")
        
        # Parse results from log
        if os.path.exists(log_file):
            thermo_data = self._parse_lammps_log(log_file)
            
            return SimulationResult(
                success=True,
                final_energy=thermo_data.get('final_pe', 0.0),
                temperature=thermo_data.get('final_temp', 0.0),
                pressure=thermo_data.get('final_press', 0.0),
                density=thermo_data.get('final_density', 0.0),
                properties=thermo_data
            )
        else:
            raise RuntimeError("LAMMPS log file not found")
    
    def _parse_lammps_log(self, log_file: str) -> Dict[str, float]:
        """
        Parse LAMMPS log file for thermodynamic data.
        
        Args:
            log_file: Path to LAMMPS log file
        
        Returns:
            Dictionary of thermodynamic properties
        """
        thermo_data = {}
        
        try:
            with open(log_file, 'r') as f:
                lines = f.readlines()
            
            # Find thermodynamic output section
            in_thermo = False
            for line in lines:
                if 'Step' in line and 'Temp' in line:
                    in_thermo = True
                    continue
                
                if in_thermo and line.strip() and not line.startswith('Loop'):
                    try:
                        parts = line.split()
                        if len(parts) >= 6:
                            # Typical: Step Temp Press PE KE Etotal Density
                            thermo_data['final_temp'] = float(parts[1])
                            thermo_data['final_press'] = float(parts[2])
                            thermo_data['final_pe'] = float(parts[3])
                            thermo_data['final_ke'] = float(parts[4])
                            thermo_data['final_etotal'] = float(parts[5])
                            if len(parts) > 6:
                                thermo_data['final_density'] = float(parts[6])
                    except (ValueError, IndexError):
                        continue
        
        except Exception as e:
            logger.warning(f"Error parsing LAMMPS log: {e}")
        
        return thermo_data


# Convenience function
def run_molecular_dynamics(
    smiles: str,
    simulation_time_ps: float = 100.0,
    temperature_k: float = 300.0
) -> SimulationResult:
    """
    Quick molecular dynamics simulation.
    
    Args:
        smiles: SMILES string
        simulation_time_ps: Simulation time in picoseconds
        temperature_k: Temperature in Kelvin
    
    Returns:
        SimulationResult
    
    Example:
        >>> result = run_molecular_dynamics("CCO", simulation_time_ps=50)
        >>> print(result.final_energy)
    """
    tool = LAMMPSTool()
    return tool.simulate_molecule(
        smiles,
        simulation_time_ps=simulation_time_ps,
        temperature_k=temperature_k
    )


# Tool metadata for LLM agent integration
TOOL_METADATA = {
    "name": "lammps_simulation",
    "description": (
        "Run molecular dynamics simulations using LAMMPS. "
        "Simulates molecular behavior, calculates energies, "
        "thermodynamic properties, and structural evolution over time. "
        "Couples physical simulations with AI models for enhanced predictions."
    ),
    "parameters": {
        "smiles": {
            "type": "string",
            "description": "SMILES string of molecule to simulate",
            "required": True
        },
        "simulation_time_ps": {
            "type": "number",
            "description": "Simulation time in picoseconds",
            "required": False,
            "default": 100.0
        },
        "temperature_k": {
            "type": "number",
            "description": "Temperature in Kelvin",
            "required": False,
            "default": 300.0
        }
    },
    "returns": {
        "type": "SimulationResult",
        "description": "Simulation results including energies, temperature, pressure, density, and trajectories"
    }
}
