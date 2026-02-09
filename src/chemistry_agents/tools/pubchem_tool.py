"""
PubChem Database Query Tool

This tool allows LLM agents to query the PubChem chemical database
for molecular properties, structures, and related information.

Key Features:
- Compound lookup by name, SMILES, InChI
- Property retrieval (molecular weight, formula, etc.)
- Biological activity data
- Chemical similarity search
- Compound classification and synonyms
"""

import logging
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
import time

try:
    import pubchempy as pcp
    PUBCHEM_AVAILABLE = True
except ImportError:
    PUBCHEM_AVAILABLE = False
    logging.warning("pubchempy not installed. Install with: pip install pubchempy")

from rdkit import Chem
from rdkit.Chem import Descriptors

logger = logging.getLogger(__name__)


@dataclass
class MolecularData:
    """Structured molecular data from PubChem."""
    cid: int
    iupac_name: str
    molecular_formula: str
    molecular_weight: float
    smiles: str
    inchi: str
    inchikey: str
    synonyms: List[str]
    properties: Dict[str, Any]
    bioactivity_summary: Optional[Dict[str, Any]] = None


class PubChemTool:
    """
    Tool for querying PubChem chemical database.
    
    This tool enables LLM agents to access comprehensive chemical information
    from PubChem, one of the world's largest chemical databases.
    
    Example:
        >>> tool = PubChemTool()
        >>> data = tool.search_compound("aspirin")
        >>> print(f"Molecular Weight: {data.molecular_weight}")
        >>> print(f"SMILES: {data.smiles}")
    """
    
    def __init__(self, cache_results: bool = True, max_retries: int = 3):
        """
        Initialize PubChem tool.
        
        Args:
            cache_results: Whether to cache query results
            max_retries: Maximum number of retry attempts for failed requests
        """
        if not PUBCHEM_AVAILABLE:
            raise ImportError(
                "pubchempy is required for PubChem tool. "
                "Install with: pip install pubchempy"
            )
        
        self.cache_results = cache_results
        self.max_retries = max_retries
        self._cache: Dict[str, MolecularData] = {}
        
        logger.info("PubChemTool initialized")
    
    def search_compound(
        self,
        identifier: str,
        namespace: str = "name"
    ) -> Optional[MolecularData]:
        """
        Search for a compound in PubChem.
        
        Args:
            identifier: Chemical identifier (name, SMILES, InChI, CID)
            namespace: Type of identifier ('name', 'smiles', 'inchi', 'cid')
        
        Returns:
            MolecularData object or None if not found
        
        Example:
            >>> tool = PubChemTool()
            >>> data = tool.search_compound("caffeine", namespace="name")
            >>> print(data.molecular_formula)  # C8H10N4O2
        """
        cache_key = f"{namespace}:{identifier}"
        
        # Check cache
        if self.cache_results and cache_key in self._cache:
            logger.debug(f"Cache hit for {cache_key}")
            return self._cache[cache_key]
        
        # Query PubChem with retries
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Querying PubChem for {identifier} (namespace: {namespace})")
                
                compounds = pcp.get_compounds(identifier, namespace=namespace)
                
                if not compounds:
                    logger.warning(f"No compounds found for {identifier}")
                    return None
                
                # Get first compound (most relevant)
                compound = compounds[0]
                
                # Extract comprehensive data
                molecular_data = MolecularData(
                    cid=compound.cid,
                    iupac_name=compound.iupac_name or "N/A",
                    molecular_formula=compound.molecular_formula or "N/A",
                    molecular_weight=compound.molecular_weight or 0.0,
                    smiles=compound.canonical_smiles or compound.isomeric_smiles or "N/A",
                    inchi=compound.inchi or "N/A",
                    inchikey=compound.inchikey or "N/A",
                    synonyms=compound.synonyms[:10] if compound.synonyms else [],
                    properties=self._extract_properties(compound)
                )
                
                # Try to get bioactivity data
                try:
                    bioactivity = self._get_bioactivity_summary(compound.cid)
                    molecular_data.bioactivity_summary = bioactivity
                except Exception as e:
                    logger.debug(f"Could not fetch bioactivity data: {e}")
                
                # Cache result
                if self.cache_results:
                    self._cache[cache_key] = molecular_data
                
                logger.info(f"Successfully retrieved data for CID {compound.cid}")
                return molecular_data
                
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(1 * (attempt + 1))  # Exponential backoff
                else:
                    logger.error(f"All retry attempts failed for {identifier}")
                    return None
    
    def _extract_properties(self, compound) -> Dict[str, Any]:
        """Extract additional properties from PubChem compound."""
        properties = {}
        
        # Basic properties
        try:
            properties['molecular_weight'] = compound.molecular_weight
            properties['molecular_formula'] = compound.molecular_formula
            properties['xlogp'] = compound.xlogp
            properties['complexity'] = compound.complexity
            properties['h_bond_donor_count'] = compound.h_bond_donor_count
            properties['h_bond_acceptor_count'] = compound.h_bond_acceptor_count
            properties['rotatable_bond_count'] = compound.rotatable_bond_count
            properties['heavy_atom_count'] = compound.heavy_atom_count
            properties['tpsa'] = compound.tpsa  # Topological Polar Surface Area
            properties['charge'] = compound.charge
        except AttributeError:
            pass
        
        return properties
    
    def _get_bioactivity_summary(self, cid: int) -> Dict[str, Any]:
        """
        Get bioactivity summary for a compound.
        
        Args:
            cid: PubChem Compound ID
        
        Returns:
            Dictionary with bioactivity information
        """
        # This is a simplified version - full implementation would
        # query PubChem's bioactivity API
        return {
            "cid": cid,
            "note": "Bioactivity data available via PubChem BioAssay database"
        }
    
    def search_similar_compounds(
        self,
        smiles: str,
        threshold: float = 0.85,
        max_results: int = 10
    ) -> List[MolecularData]:
        """
        Find structurally similar compounds.
        
        Args:
            smiles: SMILES string of query molecule
            threshold: Similarity threshold (0-1)
            max_results: Maximum number of results
        
        Returns:
            List of similar compounds
        """
        logger.info(f"Searching for compounds similar to: {smiles}")
        
        try:
            # Use PubChem similarity search
            results = pcp.get_compounds(smiles, namespace='smiles', searchtype='similarity')
            
            similar_compounds = []
            for compound in results[:max_results]:
                try:
                    mol_data = MolecularData(
                        cid=compound.cid,
                        iupac_name=compound.iupac_name or "N/A",
                        molecular_formula=compound.molecular_formula or "N/A",
                        molecular_weight=compound.molecular_weight or 0.0,
                        smiles=compound.canonical_smiles or "N/A",
                        inchi=compound.inchi or "N/A",
                        inchikey=compound.inchikey or "N/A",
                        synonyms=compound.synonyms[:5] if compound.synonyms else [],
                        properties=self._extract_properties(compound)
                    )
                    similar_compounds.append(mol_data)
                except Exception as e:
                    logger.debug(f"Error processing compound {compound.cid}: {e}")
            
            logger.info(f"Found {len(similar_compounds)} similar compounds")
            return similar_compounds
            
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []
    
    def get_compound_by_formula(
        self,
        formula: str,
        max_results: int = 10
    ) -> List[MolecularData]:
        """
        Find compounds by molecular formula.
        
        Args:
            formula: Molecular formula (e.g., "C6H12O6")
            max_results: Maximum number of results
        
        Returns:
            List of matching compounds
        """
        logger.info(f"Searching for compounds with formula: {formula}")
        
        try:
            compounds = pcp.get_compounds(formula, namespace='formula')[:max_results]
            
            results = []
            for compound in compounds:
                try:
                    mol_data = MolecularData(
                        cid=compound.cid,
                        iupac_name=compound.iupac_name or "N/A",
                        molecular_formula=compound.molecular_formula or "N/A",
                        molecular_weight=compound.molecular_weight or 0.0,
                        smiles=compound.canonical_smiles or "N/A",
                        inchi=compound.inchi or "N/A",
                        inchikey=compound.inchikey or "N/A",
                        synonyms=compound.synonyms[:5] if compound.synonyms else [],
                        properties=self._extract_properties(compound)
                    )
                    results.append(mol_data)
                except Exception as e:
                    logger.debug(f"Error processing compound: {e}")
            
            return results
            
        except Exception as e:
            logger.error(f"Formula search failed: {e}")
            return []
    
    def get_compound_image_url(self, identifier: str, namespace: str = "name") -> Optional[str]:
        """
        Get PubChem image URL for a compound.
        
        Args:
            identifier: Chemical identifier
            namespace: Type of identifier
        
        Returns:
            URL to compound structure image
        """
        compound_data = self.search_compound(identifier, namespace)
        if compound_data:
            return f"https://pubchem.ncbi.nlm.nih.gov/image/imgsrv.fcgi?cid={compound_data.cid}&t=l"
        return None
    
    def clear_cache(self):
        """Clear the query cache."""
        self._cache.clear()
        logger.info("Cache cleared")


# Convenience function for quick queries
def query_pubchem(
    identifier: str,
    namespace: str = "name",
    property_name: Optional[str] = None
) -> Union[MolecularData, Any]:
    """
    Quick PubChem query function.
    
    Args:
        identifier: Chemical identifier
        namespace: Type of identifier
        property_name: Specific property to return (optional)
    
    Returns:
        MolecularData object or specific property value
    
    Example:
        >>> data = query_pubchem("aspirin")
        >>> mw = query_pubchem("aspirin", property_name="molecular_weight")
    """
    tool = PubChemTool()
    result = tool.search_compound(identifier, namespace)
    
    if result and property_name:
        if hasattr(result, property_name):
            return getattr(result, property_name)
        elif property_name in result.properties:
            return result.properties[property_name]
    
    return result


# Tool metadata for LLM agent integration
TOOL_METADATA = {
    "name": "pubchem_search",
    "description": (
        "Search PubChem chemical database for molecular properties, structures, "
        "and related information. Supports search by name, SMILES, InChI, or CID. "
        "Returns comprehensive molecular data including formula, weight, "
        "structure identifiers, and physicochemical properties."
    ),
    "parameters": {
        "identifier": {
            "type": "string",
            "description": "Chemical identifier (name, SMILES, InChI, or CID)",
            "required": True
        },
        "namespace": {
            "type": "string",
            "description": "Type of identifier: 'name', 'smiles', 'inchi', or 'cid'",
            "required": False,
            "default": "name"
        }
    },
    "returns": {
        "type": "MolecularData",
        "description": "Structured molecular data including CID, IUPAC name, formula, weight, SMILES, and properties"
    }
}
