//
//  RotationError.swift
//  RotationCorrection
//
//  Domain errors for the rotation correction feature.
//

import Foundation

/// Errors that can occur during rotation correction operations
enum RotationError: LocalizedError {
    case modelNotLoaded
    case predictionFailed(String)
    case imageConversionFailed
    case photoLibraryAccessDenied
    case photoNotFound
    case saveFailed(String)
    case unknownError(String)
    
    var errorDescription: String? {
        switch self {
        case .modelNotLoaded:
            return "The rotation detection model could not be loaded."
        case .predictionFailed(let message):
            return "Failed to predict rotation: \(message)"
        case .imageConversionFailed:
            return "Failed to convert image for processing."
        case .photoLibraryAccessDenied:
            return "Photo library access was denied. Please enable access in Settings."
        case .photoNotFound:
            return "The selected photo could not be found."
        case .saveFailed(let message):
            return "Failed to save photo: \(message)"
        case .unknownError(let message):
            return "An unknown error occurred: \(message)"
        }
    }
}
